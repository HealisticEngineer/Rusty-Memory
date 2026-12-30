use std::{
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, ensure};
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, Transaction, TransactionBehavior, params,
};
use zerocopy::IntoBytes;

const SCHEMA_VERSION: i64 = 2;
const MAX_DIMENSION: usize = 8192;
const FTS_TABLE: &str = "memories_fts";
const FTS_TRIGGERS: [&str; 3] = ["memories_fts_ai", "memories_fts_ad", "memories_fts_au"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ModelIdentity {
    pub fingerprint: String,
    pub dimension: usize,
    pub document_prefix: String,
    pub query_prefix: String,
    pub pooling: String,
    pub normalization: String,
    pub pipeline_version: i64,
}

impl ModelIdentity {
    pub fn new(fingerprint: String, dimension: usize, is_nomic: bool) -> Result<Self> {
        ensure!(
            (1..=MAX_DIMENSION).contains(&dimension),
            "embedding dimension {dimension} is outside sqlite-vec's supported range 1..={MAX_DIMENSION}"
        );
        ensure!(
            fingerprint.len() == 64 && fingerprint.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "invalid model fingerprint"
        );
        Ok(Self {
            fingerprint,
            dimension,
            document_prefix: if is_nomic { "search_document: " } else { "" }.into(),
            query_prefix: if is_nomic { "search_query: " } else { "" }.into(),
            pooling: "mean".into(),
            normalization: "l2".into(),
            // Increment when tokenization or embedding semantics change.
            pipeline_version: 1,
        })
    }
}

pub(crate) fn database_lock(path: &Path, exclusive: bool) -> Result<Option<File>> {
    if path == Path::new(":memory:") {
        ensure!(
            !exclusive,
            "offline operations require a file-backed database"
        );
        return Ok(None);
    }
    let resolved = resolve_path(path)?;
    let mut name = resolved
        .file_name()
        .context("database path has no file name")?
        .to_os_string();
    name.push(".rusty-memory-db-lock");
    let lock_path = resolved.with_file_name(name);
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .with_context(|| format!("failed to open database lock {}", lock_path.display()))?;
    if exclusive {
        lock.try_lock().with_context(|| {
            format!(
                "database is in use; stop all servers using {}",
                path.display()
            )
        })?;
    } else {
        lock.try_lock_shared().with_context(|| {
            format!(
                "database is locked for offline maintenance: {}",
                path.display()
            )
        })?;
    }
    Ok(Some(lock))
}

fn resolve_path(path: &Path) -> Result<PathBuf> {
    match fs::symlink_metadata(path) {
        Ok(_) => {
            return fs::canonicalize(path)
                .with_context(|| format!("failed to resolve {}", path.display()));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(error).with_context(|| format!("failed to inspect {}", path.display()));
        }
    }
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = fs::canonicalize(parent)
        .with_context(|| format!("failed to resolve {}", parent.display()))?;
    Ok(parent.join(path.file_name().context("database path has no file name")?))
}

fn table_exists(db: &Connection, name: &str) -> Result<bool> {
    Ok(db.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
        [name],
        |row| row.get(0),
    )?)
}

fn check_schema_version(db: &Connection) -> Result<i64> {
    let version: i64 = db.pragma_query_value(None, "user_version", |row| row.get(0))?;
    ensure!(
        version == 0 || version == 1 || version == SCHEMA_VERSION,
        "unsupported database schema version {version}"
    );
    Ok(version)
}

fn create_fts_schema(db: &Connection) -> Result<()> {
    db.execute_batch(
        "CREATE VIRTUAL TABLE memories_fts USING fts5(
            content,
            tag,
            content='memories',
            content_rowid='id'
        );
        CREATE TRIGGER memories_fts_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content, tag)
            VALUES (new.id, new.content, new.tag);
        END;
        CREATE TRIGGER memories_fts_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, tag)
            VALUES ('delete', old.id, old.content, old.tag);
        END;
        CREATE TRIGGER memories_fts_au AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, tag)
            VALUES ('delete', old.id, old.content, old.tag);
            INSERT INTO memories_fts(rowid, content, tag)
            VALUES (new.id, new.content, new.tag);
        END;
        INSERT INTO memories_fts(memories_fts) VALUES ('rebuild');",
    )?;
    Ok(())
}

fn validate_fts_schema(db: &Connection) -> Result<()> {
    let sql: String = db
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?1",
            [FTS_TABLE],
            |row| row.get(0),
        )
        .context("memory full-text index is missing")?;
    ensure!(
        sql.to_ascii_lowercase().contains("using fts5"),
        "memory full-text index has an unsupported schema"
    );
    let triggers: i64 = db.query_row(
        "SELECT count(*) FROM sqlite_master
         WHERE type = 'trigger' AND name IN (?1, ?2, ?3)",
        FTS_TRIGGERS,
        |row| row.get(0),
    )?;
    ensure!(
        triggers == FTS_TRIGGERS.len() as i64,
        "memory full-text index synchronization triggers are incomplete"
    );
    db.prepare("SELECT content, tag FROM memories_fts LIMIT 0")?;
    Ok(())
}

fn create_vectors(db: &Connection, dimension: usize) -> Result<()> {
    ensure!(
        (1..=MAX_DIMENSION).contains(&dimension),
        "invalid embedding dimension"
    );
    db.execute_batch(&format!(
        "CREATE VIRTUAL TABLE vec_memories USING vec0(
            memory_id INTEGER PRIMARY KEY,
            embedding float[{dimension}]
        );"
    ))?;
    Ok(())
}

fn validate_vector_schema(db: &Connection, dimension: usize) -> Result<()> {
    let sql: String = db
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'vec_memories'",
            [],
            |row| row.get(0),
        )
        .context("memory vector table is missing")?;
    let compact: String = sql
        .chars()
        .filter(|character| !character.is_whitespace())
        .collect();
    let expected = format!(
        "createvirtualtablevec_memoriesusingvec0(memory_idintegerprimarykey,embeddingfloat[{dimension}])"
    );
    ensure!(
        compact
            .trim_end_matches(';')
            .eq_ignore_ascii_case(&expected),
        "memory vector table schema does not match the configured model"
    );
    Ok(())
}

fn check_legacy_vectors(db: &Connection, identity: &ModelIdentity) -> Result<()> {
    validate_vector_schema(db, identity.dimension)?;
    let (memories, vectors): (i64, i64) = db.query_row(
        "SELECT (SELECT count(*) FROM memories), (SELECT count(*) FROM vec_memories)",
        [],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    ensure!(
        memories == vectors,
        "legacy memory and vector counts do not match"
    );
    let missing: i64 = db.query_row(
        "SELECT count(*) FROM memories WHERE id NOT IN (SELECT memory_id FROM vec_memories)",
        [],
        |row| row.get(0),
    )?;
    ensure!(missing == 0, "legacy memories have missing vectors");
    let invalid: i64 = db.query_row(
        "SELECT count(*) FROM vec_memories WHERE vec_length(embedding) != ?1",
        [identity.dimension as i64],
        |row| row.get(0),
    )?;
    ensure!(
        invalid == 0,
        "legacy vectors do not match the model dimension"
    );
    Ok(())
}

fn write_metadata(db: &Connection, identity: &ModelIdentity) -> Result<()> {
    db.execute_batch(
        "CREATE TABLE embedding_metadata (
            id INTEGER PRIMARY KEY CHECK(id = 1),
            fingerprint TEXT NOT NULL,
            dimension INTEGER NOT NULL,
            document_prefix TEXT NOT NULL,
            query_prefix TEXT NOT NULL,
            pooling TEXT NOT NULL,
            normalization TEXT NOT NULL,
            pipeline_version INTEGER NOT NULL
        );",
    )?;
    db.execute(
        "INSERT INTO embedding_metadata VALUES (1, ?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![
            identity.fingerprint,
            identity.dimension as i64,
            identity.document_prefix,
            identity.query_prefix,
            identity.pooling,
            identity.normalization,
            identity.pipeline_version,
        ],
    )?;
    db.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    Ok(())
}

fn read_metadata(db: &Connection) -> Result<ModelIdentity> {
    let count: i64 = db.query_row("SELECT count(*) FROM embedding_metadata", [], |row| {
        row.get(0)
    })?;
    ensure!(count == 1, "invalid embedding metadata: expected one row");
    db.query_row(
        "SELECT fingerprint, dimension, document_prefix, query_prefix, pooling, normalization, pipeline_version
         FROM embedding_metadata WHERE id = 1",
        [],
        |row| {
            let dimension: i64 = row.get(1)?;
            let dimension = usize::try_from(dimension).map_err(|error| {
                rusqlite::Error::FromSqlConversionFailure(
                    1,
                    rusqlite::types::Type::Integer,
                    Box::new(error),
                )
            })?;
            Ok(ModelIdentity {
                fingerprint: row.get(0)?,
                dimension,
                document_prefix: row.get(2)?,
                query_prefix: row.get(3)?,
                pooling: row.get(4)?,
                normalization: row.get(5)?,
                pipeline_version: row.get(6)?,
            })
        },
    )
    .context("invalid embedding metadata")
}

pub(crate) fn prepare(db: &Connection, identity: &ModelIdentity, adopt_legacy: bool) -> Result<()> {
    let transaction = Transaction::new_unchecked(db, TransactionBehavior::Immediate)?;
    let version = check_schema_version(&transaction)?;
    let has_memories = table_exists(&transaction, "memories")?;
    let has_vectors = table_exists(&transaction, "vec_memories")?;
    if version == SCHEMA_VERSION {
        ensure!(!adopt_legacy, "database already has embedding metadata");
        ensure!(
            has_memories && has_vectors,
            "memory database schema is incomplete"
        );
        let stored = read_metadata(&transaction)?;
        ensure!(
            stored == *identity,
            "embedding model or pipeline does not match this database (stored SHA-256 {}, dimension {}; configured SHA-256 {}, dimension {}); rebuild with the migrate command",
            stored.fingerprint,
            stored.dimension,
            identity.fingerprint,
            identity.dimension
        );
        validate_vector_schema(&transaction, identity.dimension)?;
        validate_fts_schema(&transaction)?;
    } else if version == 1 {
        ensure!(!adopt_legacy, "database already has embedding metadata");
        ensure!(
            has_memories && has_vectors,
            "memory database schema is incomplete"
        );
        let stored = read_metadata(&transaction)?;
        ensure!(
            stored == *identity,
            "embedding model or pipeline does not match this database (stored SHA-256 {}, dimension {}; configured SHA-256 {}, dimension {}); rebuild with the migrate command",
            stored.fingerprint,
            stored.dimension,
            identity.fingerprint,
            identity.dimension
        );
        validate_vector_schema(&transaction, identity.dimension)?;
        create_fts_schema(&transaction)?;
        transaction.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    } else {
        ensure!(
            !table_exists(&transaction, "embedding_metadata")?,
            "unversioned database has unexpected embedding metadata"
        );
        ensure!(
            has_memories == has_vectors,
            "memory database schema is incomplete"
        );
        if has_memories {
            let count: i64 =
                transaction.query_row("SELECT count(*) FROM memories", [], |row| row.get(0))?;
            if count > 0 {
                ensure!(
                    adopt_legacy,
                    "legacy database has unknown embedding provenance; use migrate or explicitly adopt the original model"
                );
                check_legacy_vectors(&transaction, identity)?;
            } else {
                let vectors: i64 =
                    transaction
                        .query_row("SELECT count(*) FROM vec_memories", [], |row| row.get(0))?;
                ensure!(vectors == 0, "legacy database has vectors without memories");
                transaction.execute_batch("DROP TABLE vec_memories;")?;
                create_vectors(&transaction, identity.dimension)?;
            }
        } else {
            ensure!(!adopt_legacy, "no legacy memory database to adopt");
            let other_tables: i64 = transaction.query_row(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
                [],
                |row| row.get(0),
            )?;
            ensure!(other_tables == 0, "database contains unrelated tables");
            transaction.execute_batch(
                "CREATE TABLE memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    tag TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );",
            )?;
            create_vectors(&transaction, identity.dimension)?;
        }
        write_metadata(&transaction, identity)?;
        create_fts_schema(&transaction)?;
    }
    transaction.commit()?;
    Ok(())
}

pub(crate) fn migrate(
    source_path: &Path,
    destination_path: &Path,
    identity: &ModelIdentity,
    mut embed: impl FnMut(&str) -> Result<Vec<f32>>,
) -> Result<usize> {
    ensure!(
        source_path.is_file(),
        "source database does not exist: {}",
        source_path.display()
    );
    ensure!(
        destination_path != Path::new(":memory:"),
        "destination must be file-backed"
    );
    let source_resolved = resolve_path(source_path)?;
    let destination_resolved = resolve_path(destination_path)?;
    ensure!(
        source_resolved != destination_resolved,
        "source and destination must be different"
    );
    let _source_lock = database_lock(source_path, true)?;
    let _destination_lock = database_lock(destination_path, true)?;
    ensure!(
        fs::symlink_metadata(destination_path)
            .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound),
        "destination already exists or cannot be inspected: {}",
        destination_path.display()
    );
    let source = Connection::open_with_flags(source_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .context("failed to open source database")?;
    source.execute_batch("BEGIN")?;
    check_schema_version(&source)?;
    ensure!(
        table_exists(&source, "memories")?,
        "source has no memories table"
    );
    let sequence: Option<i64> = if table_exists(&source, "sqlite_sequence")? {
        source
            .query_row(
                "SELECT seq FROM sqlite_sequence WHERE name = 'memories'",
                [],
                |row| row.get(0),
            )
            .optional()?
    } else {
        None
    };

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let timestamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let mut temp_name = destination_resolved
        .file_name()
        .context("destination has no filename")?
        .to_os_string();
    temp_name.push(format!(
        ".rusty-memory-migrate-{timestamp}-{}-{}.tmp",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let temporary = destination_resolved.with_file_name(temp_name);
    let mut temporary_options = OpenOptions::new();
    temporary_options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        temporary_options.mode(0o600);
    }
    temporary_options
        .open(&temporary)
        .with_context(|| format!("failed to create {}", temporary.display()))?;

    let result = (|| -> Result<usize> {
        let destination = Connection::open(&temporary)?;
        prepare(&destination, identity, false)?;
        let transaction = destination.unchecked_transaction()?;
        let mut statement =
            source.prepare("SELECT id, content, tag, created_at FROM memories ORDER BY id")?;
        let mut rows = statement.query([])?;
        let mut count = 0;
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let content: String = row.get(1)?;
            let tag: Option<String> = row.get(2)?;
            let created_at: Option<String> = row.get(3)?;
            let embedding =
                embed(&content).with_context(|| format!("failed to embed memory {id}"))?;
            ensure!(
                embedding.len() == identity.dimension
                    && embedding.iter().all(|value| value.is_finite()),
                "invalid embedding for memory {id}"
            );
            transaction.execute(
                "INSERT INTO memories(id, content, tag, created_at) VALUES (?1, ?2, ?3, ?4)",
                params![id, content, tag, created_at],
            )?;
            transaction.execute(
                "INSERT INTO vec_memories(memory_id, embedding) VALUES (?1, ?2)",
                params![id, embedding.as_bytes()],
            )?;
            count += 1;
        }
        if let Some(sequence) = sequence {
            transaction.execute("DELETE FROM sqlite_sequence WHERE name = 'memories'", [])?;
            transaction.execute(
                "INSERT INTO sqlite_sequence(name, seq) VALUES ('memories', ?1)",
                [sequence],
            )?;
        }
        transaction.commit()?;
        let integrity: String =
            destination.query_row("PRAGMA integrity_check", [], |row| row.get(0))?;
        ensure!(
            integrity == "ok",
            "destination integrity check failed: {integrity}"
        );
        let vector_count: i64 =
            destination.query_row("SELECT count(*) FROM vec_memories", [], |row| row.get(0))?;
        ensure!(
            i64::try_from(count)? == vector_count,
            "destination vector count does not match memories"
        );
        destination.close().map_err(|(_, error)| error)?;
        OpenOptions::new()
            .write(true)
            .open(&temporary)?
            .sync_all()?;
        fs::hard_link(&temporary, destination_path)
            .with_context(|| format!("failed to publish {}", destination_path.display()))?;
        Ok(count)
    })();

    if let Err(error) = fs::remove_file(&temporary) {
        tracing::error!(
            "failed to remove temporary database {}: {error}",
            temporary.display()
        );
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Embedder, MemoryEngine, RecallOptions, register_vec_extension};
    use std::process::Command;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "rusty-memory-model-test-{}-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            if let Err(error) = fs::remove_dir_all(&self.0)
                && !std::thread::panicking()
            {
                panic!("failed to remove test directory: {error}");
            }
        }
    }

    fn identity(dimension: usize, digit: char) -> ModelIdentity {
        ModelIdentity::new(digit.to_string().repeat(64), dimension, false).unwrap()
    }

    fn legacy_database(path: &Path) -> Connection {
        register_vec_extension().unwrap();
        let db = Connection::open(path).unwrap();
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                tag TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_memories USING vec0(
                memory_id INTEGER PRIMARY KEY,
                embedding float[768]
            );",
        )
        .unwrap();
        db
    }

    fn insert(db: &Connection, content: &str, tag: Option<&str>, vector: &[f32]) -> i64 {
        db.execute(
            "INSERT INTO memories(content, tag, created_at) VALUES (?1, ?2, '2025-01-02 03:04:05')",
            params![content, tag],
        )
        .unwrap();
        let id = db.last_insert_rowid();
        db.execute(
            "INSERT INTO vec_memories(memory_id, embedding) VALUES (?1, ?2)",
            params![id, vector.as_bytes()],
        )
        .unwrap();
        id
    }

    #[test]
    fn metadata_rejects_different_models_dimensions_and_pipeline() {
        register_vec_extension().unwrap();
        let db = Connection::open_in_memory().unwrap();
        let original = identity(3, 'a');
        prepare(&db, &original, false).unwrap();
        prepare(&db, &original, false).unwrap();
        assert!(prepare(&db, &identity(3, 'b'), false).is_err());
        assert!(prepare(&db, &identity(5, 'a'), false).is_err());
        let mut changed_prefix = original.clone();
        changed_prefix.document_prefix = "changed: ".into();
        assert!(prepare(&db, &changed_prefix, false).is_err());
        assert_eq!(read_metadata(&db).unwrap(), original);

        db.execute("UPDATE embedding_metadata SET dimension = -1", [])
            .unwrap();
        assert!(prepare(&db, &original, false).is_err());
        db.pragma_update(None, "user_version", SCHEMA_VERSION + 1)
            .unwrap();
        assert!(prepare(&db, &original, false).is_err());
        assert!(ModelIdentity::new("a".repeat(64), 0, false).is_err());
        assert!(ModelIdentity::new("a".repeat(64), MAX_DIMENSION + 1, false).is_err());
    }

    #[test]
    fn version_one_database_is_upgraded_with_backfilled_and_synchronized_fts() {
        register_vec_extension().unwrap();
        let db = Connection::open_in_memory().unwrap();
        let identity = identity(3, 'a');
        prepare(&db, &identity, false).unwrap();
        insert(
            &db,
            "configuration lives in src/database.rs",
            Some("code"),
            &[1.0, 0.0, 0.0],
        );

        db.execute_batch(
            "DROP TRIGGER memories_fts_ai;
             DROP TRIGGER memories_fts_ad;
             DROP TRIGGER memories_fts_au;
             DROP TABLE memories_fts;
             PRAGMA user_version = 1;",
        )
        .unwrap();
        assert_eq!(check_schema_version(&db).unwrap(), 1);
        prepare(&db, &identity, false).unwrap();
        assert_eq!(check_schema_version(&db).unwrap(), SCHEMA_VERSION);
        assert_eq!(read_metadata(&db).unwrap(), identity);
        assert_eq!(
            db.query_row(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH '\"src/database.rs\"'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .unwrap(),
            1
        );

        db.execute(
            "UPDATE memories SET content = 'configuration moved to src/settings.rs', tag = 'updated' WHERE id = 1",
            [],
        )
        .unwrap();
        assert_eq!(
            db.query_row(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH '\"src/database.rs\"'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .unwrap(),
            0
        );
        assert_eq!(
            db.query_row(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH '\"updated\"'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .unwrap(),
            1
        );
        db.execute("DELETE FROM memories WHERE id = 1", []).unwrap();
        assert_eq!(
            db.query_row(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH '\"updated\"'",
                [],
                |row| row.get::<_, i64>(0),
            )
            .unwrap(),
            0
        );
    }

    #[test]
    fn legacy_adoption_requires_confirmation_and_correct_dimensions() {
        let dir = TestDir::new();
        let db = legacy_database(&dir.0.join("legacy.db"));
        let mut vector = vec![0.0_f32; 768];
        vector[1] = 1.0;
        insert(&db, "legacy memory", Some("legacy"), &vector);
        assert!(prepare(&db, &identity(768, 'a'), false).is_err());
        assert_eq!(check_schema_version(&db).unwrap(), 0);
        assert!(!table_exists(&db, "embedding_metadata").unwrap());
        assert!(prepare(&db, &identity(5, 'a'), true).is_err());
        prepare(&db, &identity(768, 'a'), true).unwrap();
        assert_eq!(read_metadata(&db).unwrap(), identity(768, 'a'));
        assert!(prepare(&db, &identity(768, 'a'), true).is_err());
        let actual: String = db
            .query_row("SELECT content FROM memories", [], |row| row.get(0))
            .unwrap();
        assert_eq!(actual, "legacy memory");
    }

    #[test]
    fn legacy_adoption_rejects_missing_vectors_without_mutating_metadata() {
        let dir = TestDir::new();
        let db = legacy_database(&dir.0.join("legacy.db"));
        let mut vector = vec![0.0_f32; 768];
        vector[0] = 1.0;
        let id = insert(&db, "missing vector", None, &vector);
        db.execute("DELETE FROM vec_memories WHERE memory_id = ?1", [id])
            .unwrap();
        assert!(prepare(&db, &identity(768, 'a'), true).is_err());
        assert_eq!(check_schema_version(&db).unwrap(), 0);
        assert!(!table_exists(&db, "embedding_metadata").unwrap());
        assert_eq!(
            db.query_row("SELECT count(*) FROM memories", [], |row| row
                .get::<_, i64>(0))
                .unwrap(),
            1
        );
    }

    #[test]
    fn empty_legacy_database_can_use_a_new_dimension() {
        let dir = TestDir::new();
        let db = legacy_database(&dir.0.join("empty.db"));
        prepare(&db, &identity(5, 'a'), false).unwrap();
        validate_vector_schema(&db, 5).unwrap();
        assert_eq!(read_metadata(&db).unwrap().dimension, 5);
    }

    #[test]
    fn migration_rebuilds_legacy_text_without_knowing_the_old_model() {
        let dir = TestDir::new();
        let source_path = dir.0.join("legacy.db");
        let destination_path = dir.0.join("rebuilt.db");
        let db = legacy_database(&source_path);
        let mut vector = vec![0.0_f32; 768];
        vector[0] = 1.0;
        insert(&db, "legacy text", Some("test"), &vector);
        drop(db);

        let embedder = Embedder::for_test(5, 'b');
        assert_eq!(
            migrate(
                &source_path,
                &destination_path,
                &embedder.identity,
                |text| { embedder.document(text) }
            )
            .unwrap(),
            1
        );
        let source = Connection::open(&source_path).unwrap();
        assert_eq!(check_schema_version(&source).unwrap(), 0);
        assert!(!table_exists(&source, "embedding_metadata").unwrap());
        let destination = Connection::open(&destination_path).unwrap();
        assert_eq!(read_metadata(&destination).unwrap(), embedder.identity);
        assert_eq!(
            destination
                .query_row("SELECT content FROM memories", [], |row| row
                    .get::<_, String>(0))
                .unwrap(),
            "legacy text"
        );
    }

    #[test]
    fn migration_reembeds_and_preserves_memory_data_and_sequence() {
        let dir = TestDir::new();
        let source_path = dir.0.join("source.db");
        let destination_path = dir.0.join("new.db");
        register_vec_extension().unwrap();
        let source = Connection::open(&source_path).unwrap();
        prepare(&source, &identity(3, 'a'), false).unwrap();
        insert(&source, "first", Some("tag"), &[1.0, 0.0, 0.0]);
        insert(&source, "second", None, &[0.0, 1.0, 0.0]);
        let deleted_id = insert(&source, "deleted", None, &[0.0, 0.0, 1.0]);
        source
            .execute(
                "DELETE FROM vec_memories WHERE memory_id = ?1",
                [deleted_id],
            )
            .unwrap();
        source
            .execute("DELETE FROM memories WHERE id = ?1", [deleted_id])
            .unwrap();
        drop(source);

        let embedder = Embedder::for_test(5, 'b');
        let count = migrate(
            &source_path,
            &destination_path,
            &embedder.identity,
            |text| embedder.document(text),
        )
        .unwrap();
        assert_eq!(count, 2);
        let source = Connection::open(&source_path).unwrap();
        assert_eq!(read_metadata(&source).unwrap(), identity(3, 'a'));
        let destination = Connection::open(&destination_path).unwrap();
        assert_eq!(read_metadata(&destination).unwrap(), identity(5, 'b'));
        let saved: (String, Option<String>, String) = destination
            .query_row(
                "SELECT content, tag, created_at FROM memories WHERE id = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(
            saved,
            (
                "first".into(),
                Some("tag".into()),
                "2025-01-02 03:04:05".into()
            )
        );
        let dimension: i64 = destination
            .query_row(
                "SELECT vec_length(embedding) FROM vec_memories WHERE memory_id = 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(dimension, 5);
        let mut engine = MemoryEngine {
            embedder,
            db: destination,
            _db_lock: None,
        };
        assert!(
            engine
                .recall("first", &RecallOptions::semantic(5))
                .unwrap()
                .contains("first")
        );
        assert_eq!(
            engine.remember("after migration", None).unwrap(),
            deleted_id + 1
        );
    }

    #[test]
    fn failed_migration_never_overwrites_or_publishes_partial_data() {
        let dir = TestDir::new();
        let source_path = dir.0.join("source.db");
        let destination_path = dir.0.join("destination.db");
        register_vec_extension().unwrap();
        let source = Connection::open(&source_path).unwrap();
        prepare(&source, &identity(3, 'a'), false).unwrap();
        insert(&source, "first", None, &[1.0, 0.0, 0.0]);
        insert(&source, "second", None, &[0.0, 1.0, 0.0]);
        drop(source);
        let embedder = Embedder::for_test(5, 'b');
        assert!(
            migrate(
                &dir.0.join("missing.db"),
                &destination_path,
                &embedder.identity,
                |_| Ok(vec![0.0; 5])
            )
            .is_err()
        );
        assert!(
            migrate(&source_path, &source_path, &embedder.identity, |_| Ok(
                vec![0.0; 5]
            ))
            .is_err()
        );
        fs::write(&destination_path, b"existing").unwrap();
        assert!(
            migrate(&source_path, &destination_path, &embedder.identity, |_| Ok(
                vec![0.0; 5]
            ))
            .is_err()
        );
        assert_eq!(fs::read(&destination_path).unwrap(), b"existing");
        fs::remove_file(&destination_path).unwrap();

        let result = migrate(
            &source_path,
            &destination_path,
            &embedder.identity,
            |text| {
                if text == "second" {
                    anyhow::bail!("simulated embedding failure");
                }
                embedder.document(text)
            },
        );
        assert!(result.is_err());
        assert!(!destination_path.exists());
        assert!(
            migrate(&source_path, &destination_path, &embedder.identity, |_| Ok(
                vec![1.0; 3]
            ))
            .is_err()
        );
        assert!(!destination_path.exists());
        assert!(!fs::read_dir(&dir.0).unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains("rusty-memory-migrate-")
        }));
        let source = Connection::open(&source_path).unwrap();
        let count: i64 = source
            .query_row("SELECT count(*) FROM memories", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 2);
    }

    #[test]
    fn lock_process_helper() {
        let Ok(path) = std::env::var("RUSTY_MEMORY_LOCK_TEST_DB") else {
            return;
        };
        assert!(database_lock(Path::new(&path), true).is_err());
    }

    #[test]
    fn exclusive_maintenance_lock_conflicts_with_server_processes() {
        let dir = TestDir::new();
        let path = dir.0.join("memory.db");
        fs::write(&path, b"").unwrap();
        let shared = database_lock(&path, false).unwrap();
        let second_shared = database_lock(&path, false).unwrap();
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "database::tests::lock_process_helper"])
            .env("RUSTY_MEMORY_LOCK_TEST_DB", &path)
            .status()
            .unwrap();
        assert!(status.success());
        assert!(database_lock(&path, true).is_err());
        let destination = dir.0.join("destination.db");
        assert!(migrate(&path, &destination, &identity(3, 'a'), |_| Ok(vec![0.0; 3])).is_err());
        assert!(!destination.exists());
        drop(shared);
        drop(second_shared);
        assert!(database_lock(&path, true).is_ok());
    }

    #[test]
    fn simultaneous_server_initialization_uses_one_consistent_identity() {
        let dir = TestDir::new();
        let path = dir.0.join("simultaneous.db");
        register_vec_extension().unwrap();
        drop(Connection::open(&path).unwrap());
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let mut threads = Vec::new();
        for _ in 0..2 {
            let path = path.clone();
            let barrier = std::sync::Arc::clone(&barrier);
            threads.push(std::thread::spawn(move || {
                let _lock = database_lock(&path, false).unwrap();
                let db = Connection::open(&path).unwrap();
                barrier.wait();
                prepare(&db, &identity(3, 'a'), false).unwrap();
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
        let db = Connection::open(&path).unwrap();
        assert_eq!(read_metadata(&db).unwrap(), identity(3, 'a'));
    }
}
