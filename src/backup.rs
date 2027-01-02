use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow, ensure};
use rusqlite::{Connection, backup::StepResult};

pub struct BackupManager {
    directory: PathBuf,
    prefix: OsString,
    interval: Duration,
}

impl BackupManager {
    pub fn new(database: &Path, interval: Duration) -> Result<Self> {
        let database = fs::canonicalize(database)
            .with_context(|| format!("failed to resolve database path {}", database.display()))?;
        let directory = database
            .parent()
            .context("database path has no parent directory")?
            .to_path_buf();
        let mut prefix = database
            .file_name()
            .context("database path has no filename")?
            .to_os_string();
        prefix.push(".rusty-memory-backup-");
        Ok(Self {
            directory,
            prefix,
            interval,
        })
    }

    fn path(&self, suffix: &str) -> PathBuf {
        let mut name = self.prefix.clone();
        name.push(suffix);
        self.directory.join(name)
    }

    pub fn run(&self, source: &Connection) -> Result<Duration> {
        self.run_with_clock(source, current_time_nanos)
    }

    fn run_with_clock(
        &self,
        source: &Connection,
        clock: impl Fn() -> Result<u128>,
    ) -> Result<Duration> {
        let lock_path = self.path("lock");
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .with_context(|| format!("failed to open backup lock {}", lock_path.display()))?;
        lock.lock().context("failed to acquire backup lock")?;

        let mut backups = self.managed_files()?;
        for path in &backups.temporary {
            fs::remove_file(path)
                .with_context(|| format!("failed to remove temporary backup {}", path.display()))?;
        }
        self.retain_two(&mut backups.completed)?;

        let now = clock()?;
        if let Some((latest, _)) = backups.completed.last() {
            ensure!(
                now >= *latest,
                "system clock is earlier than the newest backup"
            );
            if now - latest < self.interval.as_nanos() {
                let elapsed = Duration::from_nanos(
                    u64::try_from(now - latest)
                        .context("backup elapsed time exceeds the supported range")?,
                );
                return Ok(self.interval - elapsed);
            }
        }

        let temporary = self.create_temporary(now)?;
        let result = (|| -> Result<PathBuf> {
            let mut destination = Connection::open(&temporary)
                .with_context(|| format!("failed to open backup {}", temporary.display()))?;
            {
                let backup = rusqlite::backup::Backup::new(source, &mut destination)?;
                match backup.step(-1)? {
                    StepResult::Done => {}
                    result => return Err(anyhow!("SQLite backup did not complete: {result:?}")),
                }
            }
            let mode: String =
                destination.query_row("PRAGMA journal_mode=DELETE", [], |row| row.get(0))?;
            ensure!(
                mode.eq_ignore_ascii_case("delete"),
                "backup is not self-contained"
            );
            destination
                .close()
                .map_err(|(_, error)| error)
                .context("failed to close backup database")?;
            OpenOptions::new()
                .write(true)
                .open(&temporary)
                .with_context(|| format!("failed to open backup for sync {}", temporary.display()))?
                .sync_all()
                .context("failed to sync backup")?;

            let timestamp = clock()?;
            ensure!(
                timestamp >= now,
                "system clock moved backwards during backup"
            );
            let completed = self.path(&format!("{timestamp:039}.db"));
            // A hard link publishes atomically without replacing an existing backup.
            fs::hard_link(&temporary, &completed)
                .with_context(|| format!("failed to publish backup {}", completed.display()))?;
            Ok(completed)
        })();

        if let Err(error) = fs::remove_file(&temporary) {
            tracing::error!(
                "failed to remove temporary backup {}: {error}",
                temporary.display()
            );
        }
        let completed = result?;
        tracing::info!("created database backup {}", completed.display());
        let mut backups = self.managed_files()?.completed;
        self.retain_two(&mut backups)?;
        Ok(self.interval)
    }

    fn create_temporary(&self, timestamp: u128) -> Result<PathBuf> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = self.path(&format!(
            "tmp-{timestamp:039}-{:010}-{id:020}.tmp",
            std::process::id()
        ));
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .with_context(|| format!("failed to create temporary backup {}", path.display()))?;
        Ok(path)
    }

    fn managed_files(&self) -> Result<ManagedFiles> {
        let mut files = ManagedFiles::default();
        for entry in fs::read_dir(&self.directory)
            .with_context(|| format!("failed to read {}", self.directory.display()))?
        {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let name = entry.file_name();
            let Some(suffix) = name
                .as_encoded_bytes()
                .strip_prefix(self.prefix.as_encoded_bytes())
            else {
                continue;
            };
            if suffix.len() == 42
                && suffix.ends_with(b".db")
                && suffix[..39].iter().all(u8::is_ascii_digit)
            {
                if let Ok(timestamp) = std::str::from_utf8(&suffix[..39])?.parse::<u128>() {
                    files.completed.push((timestamp, entry.path()));
                }
            } else if is_temporary_name(suffix) {
                files.temporary.push(entry.path());
            }
        }
        files
            .completed
            .sort_unstable_by_key(|(timestamp, _)| *timestamp);
        Ok(files)
    }

    fn retain_two(&self, backups: &mut Vec<(u128, PathBuf)>) -> Result<()> {
        Self::retain_two_with(backups, |path| fs::remove_file(path))
    }

    fn retain_two_with(
        backups: &mut Vec<(u128, PathBuf)>,
        mut remove: impl FnMut(&Path) -> std::io::Result<()>,
    ) -> Result<()> {
        let expired = backups.len().saturating_sub(2);
        for (_, path) in backups.iter().take(expired) {
            remove(path)
                .with_context(|| format!("failed to remove old backup {}", path.display()))?;
        }
        backups.drain(..expired);
        Ok(())
    }
}

#[derive(Default)]
struct ManagedFiles {
    completed: Vec<(u128, PathBuf)>,
    temporary: Vec<PathBuf>,
}

fn is_temporary_name(name: &[u8]) -> bool {
    let name = name
        .strip_suffix(b"-journal")
        .or_else(|| name.strip_suffix(b"-wal"))
        .or_else(|| name.strip_suffix(b"-shm"))
        .unwrap_or(name);
    name.len() == 79
        && name.starts_with(b"tmp-")
        && name[4..43].iter().all(u8::is_ascii_digit)
        && name[43] == b'-'
        && name[44..54].iter().all(u8::is_ascii_digit)
        && name[54] == b'-'
        && name[55..75].iter().all(u8::is_ascii_digit)
        && &name[75..] == b".tmp"
}

fn current_time_nanos() -> Result<u128> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before the Unix epoch")?
        .as_nanos())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        EngineClient, MemoryEngine, initialize_schema, register_vec_extension,
        start_backup_scheduler,
    };
    use std::sync::Arc;
    use std::{process::Command, sync::atomic::AtomicU64};

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "rusty-memory-backup-test-{}-{}-{}",
                std::process::id(),
                current_time_nanos().unwrap(),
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

    fn run_at(manager: &BackupManager, source: &Connection, nanos: u128) -> Result<Duration> {
        manager.run_with_clock(source, || Ok(nanos))
    }

    #[test]
    fn snapshots_wal_vectors_and_restores_recall() {
        let directory = TestDir::new();
        let path = directory.0.join("memory.db");
        register_vec_extension().unwrap();
        let db = Connection::open(&path).unwrap();
        let mode: String = db
            .query_row("PRAGMA journal_mode=WAL", [], |row| row.get(0))
            .unwrap();
        assert_eq!(mode.to_ascii_lowercase(), "wal");
        initialize_schema(&db).unwrap();
        let mut engine = MemoryEngine::for_test().unwrap();
        engine.db = db;
        let original = engine.remember("backup test memory", Some("wal")).unwrap();
        let current = engine
            .supersede(original, "backup test memory updated", None, false)
            .unwrap();

        let manager = BackupManager::new(&path, Duration::from_secs(900)).unwrap();
        run_at(&manager, &engine.db, 1_000_000_000_000).unwrap();
        let backups = manager.managed_files().unwrap().completed;
        assert_eq!(backups.len(), 1);
        assert!(path.with_extension("db-wal").exists());
        let restored = Connection::open(&backups[0].1).unwrap();
        assert_eq!(
            restored
                .query_row("PRAGMA integrity_check", [], |row| row.get::<_, String>(0))
                .unwrap(),
            "ok"
        );
        engine.db = restored;
        let recalled = engine
            .recall("backup test memory", &crate::RecallOptions::semantic(5))
            .unwrap();
        assert!(recalled.contains("backup test memory"));
        assert!(recalled.contains("tag: wal"));
        let history = engine.history(current, None, 10).unwrap();
        assert!(history.contains("status: superseded"));
        assert!(history.contains("backup test memory updated"));
    }

    #[tokio::test]
    async fn scheduler_routes_snapshots_through_the_engine_worker() {
        let directory = TestDir::new();
        let path = directory.0.join("memory.db");
        drop(Connection::open(&path).unwrap());
        let engine = EngineClient::start_worker(MemoryEngine::for_test)
            .await
            .unwrap();
        engine
            .remember("scheduled backup".to_string(), None)
            .await
            .unwrap();
        let interval = Duration::from_millis(40);
        let manager = Arc::new(BackupManager::new(&path, interval).unwrap());
        let scheduler = start_backup_scheduler(engine.clone(), Arc::clone(&manager), interval);
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if !manager.managed_files().unwrap().completed.is_empty() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        engine.backup(Arc::clone(&manager)).await.unwrap();
        scheduler.abort();
        let _ = scheduler.await;

        let backups = manager.managed_files().unwrap().completed;
        let restored = Connection::open(&backups[0].1).unwrap();
        let content: String = restored
            .query_row("SELECT content FROM memories", [], |row| row.get(0))
            .unwrap();
        assert_eq!(content, "scheduled backup");
    }

    #[test]
    fn rotation_respects_interval_and_leaves_unrelated_files() {
        let directory = TestDir::new();
        let path = directory.0.join("memory.db");
        let source = Connection::open(&path).unwrap();
        source
            .execute_batch("CREATE TABLE example (value TEXT);")
            .unwrap();
        let manager = BackupManager::new(&path, Duration::from_nanos(10)).unwrap();
        let unrelated = directory.0.join("memory.db.rusty-memory-backup-other.db");
        fs::write(&unrelated, b"unrelated").unwrap();
        let temporary = manager.create_temporary(1).unwrap();
        let journal = PathBuf::from(format!("{}-journal", temporary.display()));
        fs::write(&journal, b"stale").unwrap();

        assert_eq!(
            run_at(&manager, &source, 100).unwrap(),
            Duration::from_nanos(10)
        );
        assert!(!temporary.exists());
        assert!(!journal.exists());
        assert_eq!(
            run_at(&manager, &source, 105).unwrap(),
            Duration::from_nanos(5)
        );
        assert_eq!(manager.managed_files().unwrap().completed.len(), 1);
        run_at(&manager, &source, 110).unwrap();
        run_at(&manager, &source, 120).unwrap();
        let timestamps: Vec<_> = manager
            .managed_files()
            .unwrap()
            .completed
            .into_iter()
            .map(|(timestamp, _)| timestamp)
            .collect();
        assert_eq!(timestamps, [110, 120]);
        assert!(path.exists());
        assert_eq!(fs::read(unrelated).unwrap(), b"unrelated");
    }

    #[test]
    fn failed_publication_keeps_existing_backups_and_retries() {
        let directory = TestDir::new();
        let path = directory.0.join("memory.db");
        let source = Connection::open(&path).unwrap();
        source
            .execute_batch("CREATE TABLE example (value TEXT);")
            .unwrap();
        let manager = BackupManager::new(&path, Duration::from_nanos(10)).unwrap();
        run_at(&manager, &source, 100).unwrap();
        run_at(&manager, &source, 110).unwrap();
        let before = manager.managed_files().unwrap().completed;
        let blocked = manager.path(&format!("{:039}.db", 120));
        fs::create_dir(&blocked).unwrap();

        assert!(run_at(&manager, &source, 120).is_err());
        assert_eq!(manager.managed_files().unwrap().completed, before);
        assert!(manager.managed_files().unwrap().temporary.is_empty());
        fs::remove_dir(blocked).unwrap();
        run_at(&manager, &source, 120).unwrap();
        assert_eq!(manager.managed_files().unwrap().completed.len(), 2);
        assert!(!before[0].1.exists());
        assert!(before[1].1.exists());
    }

    #[test]
    fn failed_sqlite_snapshot_preserves_backups() {
        let directory = TestDir::new();
        let path = directory.0.join("memory.db");
        let source = Connection::open(&path).unwrap();
        source
            .execute_batch("CREATE TABLE example (value TEXT);")
            .unwrap();
        let manager = BackupManager::new(&path, Duration::from_nanos(10)).unwrap();
        run_at(&manager, &source, 100).unwrap();
        let before = manager.managed_files().unwrap().completed;
        source
            .execute_batch("BEGIN IMMEDIATE; INSERT INTO example VALUES ('pending');")
            .unwrap();
        assert!(run_at(&manager, &source, 110).is_err());
        assert_eq!(manager.managed_files().unwrap().completed, before);
        source.execute_batch("ROLLBACK;").unwrap();
        run_at(&manager, &source, 110).unwrap();
        assert_eq!(manager.managed_files().unwrap().completed.len(), 2);
    }

    #[test]
    fn cleanup_failure_is_reported_and_can_be_retried() {
        let directory = TestDir::new();
        let path = directory.0.join("memory.db");
        let _source = Connection::open(&path).unwrap();
        let manager = BackupManager::new(&path, Duration::from_nanos(10)).unwrap();
        for timestamp in [100, 110, 120, 130] {
            fs::write(manager.path(&format!("{timestamp:039}.db")), b"backup").unwrap();
        }
        let mut backups = manager.managed_files().unwrap().completed;
        let mut attempts = 0;
        let result = BackupManager::retain_two_with(&mut backups, |path| {
            attempts += 1;
            if attempts == 2 {
                return Err(std::io::Error::other("simulated cleanup failure"));
            }
            fs::remove_file(path)
        });
        assert!(result.is_err());
        let mut remaining = manager.managed_files().unwrap().completed;
        assert_eq!(remaining.len(), 3);
        manager.retain_two(&mut remaining).unwrap();
        assert_eq!(remaining.len(), 2);
        assert_eq!(remaining[0].0, 120);
        assert_eq!(remaining[1].0, 130);
    }

    #[test]
    fn backup_process_helper() {
        let Ok(path) = std::env::var("RUSTY_MEMORY_BACKUP_TEST_DB") else {
            return;
        };
        let nanos = std::env::var("RUSTY_MEMORY_BACKUP_TEST_TIME")
            .unwrap()
            .parse()
            .unwrap();
        let source = Connection::open(&path).unwrap();
        let manager = BackupManager::new(Path::new(&path), Duration::from_nanos(10)).unwrap();
        run_at(&manager, &source, nanos).unwrap();
    }

    #[test]
    fn processes_coordinate_shared_backups_and_retention() {
        let directory = TestDir::new();
        let path = directory.0.join("memory.db");
        let source = Connection::open(&path).unwrap();
        source
            .execute_batch("CREATE TABLE example (value TEXT);")
            .unwrap();
        let manager = BackupManager::new(&path, Duration::from_nanos(10)).unwrap();
        for timestamp in [100, 110, 120] {
            let mut children = Vec::new();
            for _ in 0..4 {
                children.push(
                    Command::new(std::env::current_exe().unwrap())
                        .args(["--exact", "backup::tests::backup_process_helper"])
                        .env("RUSTY_MEMORY_BACKUP_TEST_DB", &path)
                        .env("RUSTY_MEMORY_BACKUP_TEST_TIME", timestamp.to_string())
                        .spawn()
                        .unwrap(),
                );
            }
            for mut child in children {
                assert!(child.wait().unwrap().success());
            }
        }
        let timestamps: Vec<_> = manager
            .managed_files()
            .unwrap()
            .completed
            .into_iter()
            .map(|(timestamp, _)| timestamp)
            .collect();
        assert_eq!(timestamps, [110, 120]);
    }
}
