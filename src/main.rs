use std::{
    path::Path,
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

mod backup;

use anyhow::{Context, Result, anyhow, ensure};
use llama_cpp_2::{
    context::params::{LlamaContextParams, LlamaPoolingType},
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{LlamaModel, params::LlamaModelParams},
    token::LlamaToken,
};
use rmcp::{
    ServerHandler, ServiceExt,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{ServerCapabilities, ServerConfig},
    schemars::JsonSchema,
    tool, tool_handler, tool_router,
};
use rusqlite::{Connection, params};
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot};
use tracing_subscriber::EnvFilter;
use zerocopy::IntoBytes;

const EMBEDDING_DIM: usize = 768;
const DEFAULT_MODEL_PATH: &str = "./models/nomic-embed-text-v1.5.Q8_0.gguf";
const DEFAULT_DB_PATH: &str = "./vector_memory.db";
const BACKUP_INTERVAL: Duration = Duration::from_secs(15 * 60);
const RECALL_SQL: &str = "
    SELECT m.id, m.content, m.tag, v.distance
    FROM vec_memories v
    JOIN memories m ON m.id = v.memory_id
    WHERE v.embedding MATCH ?1
      AND k = ?2
    ORDER BY v.distance
";

type ToolResult<T> = std::result::Result<T, String>;

enum EngineCommand {
    Remember {
        content: String,
        tag: Option<String>,
        reply: oneshot::Sender<ToolResult<i64>>,
    },
    Recall {
        query: String,
        limit: usize,
        reply: oneshot::Sender<ToolResult<String>>,
    },
    Forget {
        id: i64,
        reply: oneshot::Sender<ToolResult<bool>>,
    },
    Backup {
        manager: Arc<backup::BackupManager>,
        reply: oneshot::Sender<ToolResult<Duration>>,
    },
}

#[derive(Clone)]
struct EngineClient {
    sender: mpsc::UnboundedSender<EngineCommand>,
}

impl EngineClient {
    async fn start(model_path: String, db_path: String) -> Result<Self> {
        Self::start_worker(move || MemoryEngine::open(&model_path, &db_path)).await
    }

    async fn start_worker(
        create_engine: impl FnOnce() -> Result<MemoryEngine> + Send + 'static,
    ) -> Result<Self> {
        let (sender, mut receiver) = mpsc::unbounded_channel();
        let (ready_sender, ready_receiver) = oneshot::channel();

        tokio::task::spawn_blocking(move || {
            let engine = match create_engine() {
                Ok(engine) => {
                    if ready_sender.send(Ok(())).is_err() {
                        return;
                    }
                    Arc::new(Mutex::new(engine))
                }
                Err(error) => {
                    let _ = ready_sender.send(Err(error.to_string()));
                    return;
                }
            };

            while let Some(command) = receiver.blocking_recv() {
                let mut engine = match engine.lock() {
                    Ok(engine) => engine,
                    Err(error) => {
                        tracing::error!("memory engine mutex poisoned: {error}");
                        break;
                    }
                };

                match command {
                    EngineCommand::Remember {
                        content,
                        tag,
                        reply,
                    } => {
                        let _ = reply.send(
                            engine
                                .remember(&content, tag.as_deref())
                                .map_err(|error| error.to_string()),
                        );
                    }
                    EngineCommand::Recall {
                        query,
                        limit,
                        reply,
                    } => {
                        let _ = reply.send(
                            engine
                                .recall(&query, limit)
                                .map_err(|error| error.to_string()),
                        );
                    }
                    EngineCommand::Forget { id, reply } => {
                        let _ = reply.send(engine.forget(id).map_err(|error| error.to_string()));
                    }
                    EngineCommand::Backup { manager, reply } => {
                        let _ = reply.send(
                            manager
                                .run(&engine.db)
                                .map_err(|error| format!("{error:#}")),
                        );
                    }
                }
            }
        });

        ready_receiver
            .await
            .context("memory engine worker stopped during startup")?
            .map_err(|error| anyhow!(error))?;
        Ok(Self { sender })
    }

    async fn remember(&self, content: String, tag: Option<String>) -> ToolResult<i64> {
        let (reply, result) = oneshot::channel();
        self.sender
            .send(EngineCommand::Remember {
                content,
                tag,
                reply,
            })
            .map_err(|_| "memory engine worker has stopped".to_string())?;
        result
            .await
            .map_err(|_| "memory engine worker dropped its response".to_string())?
    }

    async fn recall(&self, query: String, limit: usize) -> ToolResult<String> {
        let (reply, result) = oneshot::channel();
        self.sender
            .send(EngineCommand::Recall {
                query,
                limit,
                reply,
            })
            .map_err(|_| "memory engine worker has stopped".to_string())?;
        result
            .await
            .map_err(|_| "memory engine worker dropped its response".to_string())?
    }

    async fn forget(&self, id: i64) -> ToolResult<bool> {
        let (reply, result) = oneshot::channel();
        self.sender
            .send(EngineCommand::Forget { id, reply })
            .map_err(|_| "memory engine worker has stopped".to_string())?;
        result
            .await
            .map_err(|_| "memory engine worker dropped its response".to_string())?
    }

    async fn backup(&self, manager: Arc<backup::BackupManager>) -> ToolResult<Duration> {
        let (reply, result) = oneshot::channel();
        self.sender
            .send(EngineCommand::Backup { manager, reply })
            .map_err(|_| "memory engine worker has stopped".to_string())?;
        result
            .await
            .map_err(|_| "memory engine worker dropped its response".to_string())?
    }
}

fn auto_backup_enabled(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("true") => Ok(true),
        Some("false") => Ok(false),
        Some(_) => Err(anyhow!("MEMORY_AUTO_BACKUP must be true or false")),
    }
}

fn backup_manager(
    enabled: bool,
    path: &Path,
    interval: Duration,
) -> Result<Option<Arc<backup::BackupManager>>> {
    if enabled {
        Ok(Some(Arc::new(backup::BackupManager::new(path, interval)?)))
    } else {
        Ok(None)
    }
}

fn start_backup_scheduler(
    engine: EngineClient,
    manager: Arc<backup::BackupManager>,
    interval: Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(backup_schedule(interval, move || {
        let engine = engine.clone();
        let manager = Arc::clone(&manager);
        async move { engine.backup(manager).await }
    }))
}

async fn backup_schedule<F, Fut>(interval: Duration, mut backup: F)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = ToolResult<Duration>>,
{
    let mut delay = interval;
    loop {
        tokio::time::sleep(delay).await;
        delay = match backup().await {
            Ok(next) => next,
            Err(error) => {
                tracing::error!("automatic database backup failed: {error}");
                interval
            }
        };
    }
}

struct MemoryEngine {
    backend: Option<LlamaBackend>,
    model: Option<LlamaModel>,
    db: Connection,
    is_nomic: bool,
    #[cfg(test)]
    use_test_embeddings: bool,
}

impl MemoryEngine {
    fn open(model_path: &str, db_path: &str) -> Result<Self> {
        let mut backend = LlamaBackend::init().context("failed to initialize llama.cpp")?;
        backend.void_logs();

        ensure!(
            Path::new(model_path).is_file(),
            "embedding model does not exist: {model_path}"
        );
        let model = LlamaModel::load_from_file(&backend, model_path, &LlamaModelParams::default())
            .with_context(|| format!("failed to load embedding model at {model_path}"))?;

        register_vec_extension()?;
        let db = Connection::open(db_path)
            .with_context(|| format!("failed to open memory database at {db_path}"))?;
        initialize_schema(&db)?;

        Ok(Self {
            backend: Some(backend),
            model: Some(model),
            db,
            is_nomic: Path::new(model_path)
                .to_string_lossy()
                .to_ascii_lowercase()
                .contains("nomic"),
            #[cfg(test)]
            use_test_embeddings: false,
        })
    }

    fn remember(&mut self, content: &str, tag: Option<&str>) -> Result<i64> {
        let input = self.embedding_input(content, "search_document: ");
        let embedding = self.embed(&input)?;
        validate_embedding(&embedding)?;
        self.insert_memory(content, tag, &embedding)
    }

    fn insert_memory(
        &mut self,
        content: &str,
        tag: Option<&str>,
        embedding: &[f32],
    ) -> Result<i64> {
        validate_embedding(embedding)?;
        let transaction = self.db.transaction()?;
        transaction.execute(
            "INSERT INTO memories (content, tag) VALUES (?1, ?2)",
            params![content, tag],
        )?;
        let id = transaction.last_insert_rowid();
        transaction.execute(
            "INSERT INTO vec_memories (memory_id, embedding) VALUES (?1, ?2)",
            params![id, embedding.as_bytes()],
        )?;
        transaction.commit()?;
        Ok(id)
    }

    fn recall(&mut self, query: &str, limit: usize) -> Result<String> {
        let input = self.embedding_input(query, "search_query: ");
        let embedding = self.embed(&input)?;
        validate_embedding(&embedding)?;

        let limit = i64::try_from(limit).context("recall limit exceeds SQLite integer range")?;
        let mut statement = self.db.prepare(RECALL_SQL)?;
        let rows = statement.query_map(params![embedding.as_bytes(), limit], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, f64>(3)?,
            ))
        })?;

        let mut matches = Vec::new();
        for row in rows {
            matches.push(row?);
        }

        if matches.is_empty() {
            return Ok("No matching memories found.".to_string());
        }

        Ok(matches
            .into_iter()
            .map(|(id, content, tag, distance)| {
                format!(
                    "id: {id}, tag: {}, distance: {distance:.6}\n{content}",
                    tag.as_deref().unwrap_or("(none)")
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n"))
    }

    fn forget(&mut self, id: i64) -> Result<bool> {
        let transaction = self.db.transaction()?;
        transaction.execute("DELETE FROM vec_memories WHERE memory_id = ?1", [id])?;
        let deleted = transaction.execute("DELETE FROM memories WHERE id = ?1", [id])? > 0;
        transaction.commit()?;
        Ok(deleted)
    }

    fn embedding_input<'a>(&self, text: &'a str, prefix: &'static str) -> String {
        if self.is_nomic {
            format!("{prefix}{text}")
        } else {
            text.to_string()
        }
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        #[cfg(test)]
        if self.use_test_embeddings {
            return Ok(test_embedding(text));
        }

        let backend = self
            .backend
            .as_ref()
            .ok_or_else(|| anyhow!("embedding backend is unavailable"))?;
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| anyhow!("embedding model is unavailable"))?;

        let tokens = tokenize_with_bos(model, text);
        ensure!(!tokens.is_empty(), "tokenizer returned no tokens");
        let token_count = u32::try_from(tokens.len()).context("input has too many tokens")?;
        ensure!(
            token_count <= model.n_ctx_train(),
            "input has {token_count} tokens, exceeding the model context of {}",
            model.n_ctx_train()
        );

        let context_params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(model.n_ctx_train()))
            .with_n_batch(token_count)
            .with_embeddings(true)
            .with_pooling_type(LlamaPoolingType::Mean);
        let mut context = model.new_context(backend, context_params)?;
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        batch.add_sequence(&tokens, 0, false)?;
        context.decode(&mut batch)?;

        let mut embedding = context.embeddings_seq_ith(0)?.to_vec();
        l2_normalize(&mut embedding)?;
        Ok(embedding)
    }

    #[cfg(test)]
    fn for_test() -> Result<Self> {
        register_vec_extension()?;
        let db = Connection::open_in_memory()?;
        initialize_schema(&db)?;
        Ok(Self {
            backend: None,
            model: None,
            db,
            is_nomic: false,
            use_test_embeddings: true,
        })
    }
}

fn register_vec_extension() -> Result<()> {
    static REGISTERED: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    REGISTERED
        .get_or_init(|| unsafe {
            let result = rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute(
                sqlite_vec::sqlite3_vec_init as *const (),
            )));
            if result == rusqlite::ffi::SQLITE_OK {
                Ok(())
            } else {
                Err(format!(
                    "sqlite3_auto_extension failed with SQLite code {result}"
                ))
            }
        })
        .as_ref()
        .map_err(|error| anyhow!(error.clone()))?;
    Ok(())
}

fn initialize_schema(db: &Connection) -> Result<()> {
    db.execute_batch(&format!(
        "CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            tag TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS vec_memories USING vec0(
            memory_id INTEGER PRIMARY KEY,
            embedding float[{EMBEDDING_DIM}]
        );"
    ))?;
    Ok(())
}

fn validate_embedding(embedding: &[f32]) -> Result<()> {
    ensure!(
        embedding.len() == EMBEDDING_DIM,
        "embedding dimension mismatch: expected {EMBEDDING_DIM}, got {}",
        embedding.len()
    );
    Ok(())
}

fn l2_normalize(embedding: &mut [f32]) -> Result<()> {
    ensure!(!embedding.is_empty(), "cannot normalize an empty embedding");
    ensure!(
        embedding.iter().all(|value| value.is_finite()),
        "embedding contains a non-finite value"
    );
    let norm = embedding
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    ensure!(
        norm.is_finite() && norm > 0.0,
        "embedding has zero or invalid norm"
    );
    for value in embedding {
        *value = (f64::from(*value) / norm) as f32;
    }
    Ok(())
}

fn tokenize_with_bos(model: &LlamaModel, text: &str) -> Vec<LlamaToken> {
    let vocab = model.vocab();
    let mut tokens = vocab.tokenize(text.as_bytes(), false, false);
    let bos = vocab.bos();
    if tokens.first() != Some(&bos) {
        tokens.insert(0, bos);
    }
    tokens
}

#[cfg(test)]
fn test_embedding(text: &str) -> Vec<f32> {
    use std::hash::{Hash, Hasher};

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    let index = (hasher.finish() as usize) % EMBEDDING_DIM;
    let mut embedding = vec![0.0; EMBEDDING_DIM];
    embedding[index] = 1.0;
    embedding
}

#[derive(Debug, Deserialize, JsonSchema)]
struct RememberParams {
    content: String,
    #[serde(default)]
    tag: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct RecallParams {
    query: String,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct ForgetParams {
    id: i64,
}

#[derive(Clone)]
struct MemoryServer {
    engine: EngineClient,
    tool_router: ToolRouter<Self>,
}

impl MemoryServer {
    fn new(engine: EngineClient) -> Self {
        Self {
            engine,
            tool_router: Self::tool_router(),
        }
    }
}

#[tool_router]
impl MemoryServer {
    #[tool(
        name = "remember",
        description = "Store a text memory and optional tag."
    )]
    async fn remember(&self, Parameters(input): Parameters<RememberParams>) -> ToolResult<String> {
        let id = self.engine.remember(input.content, input.tag).await?;
        Ok(format!("Remembered memory with id {id}."))
    }

    #[tool(
        name = "recall",
        description = "Find memories semantically similar to a query."
    )]
    async fn recall(&self, Parameters(input): Parameters<RecallParams>) -> ToolResult<String> {
        self.engine
            .recall(input.query, input.limit.unwrap_or(5))
            .await
    }

    #[tool(name = "forget", description = "Delete a memory by its id.")]
    async fn forget(&self, Parameters(input): Parameters<ForgetParams>) -> ToolResult<String> {
        if self.engine.forget(input.id).await? {
            Ok(format!("Forgot memory {}.", input.id))
        } else {
            Ok(format!("No memory found with id {}.", input.id))
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for MemoryServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_instructions(
            "Persistent semantic memory backed by local llama.cpp embeddings and SQLite.",
        )
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let model_path =
        std::env::var("EMBED_MODEL_PATH").unwrap_or_else(|_| DEFAULT_MODEL_PATH.to_string());
    let db_path = std::env::var("MEMORY_DB_PATH").unwrap_or_else(|_| DEFAULT_DB_PATH.to_string());
    let auto_backup = match std::env::var("MEMORY_AUTO_BACKUP") {
        Ok(value) => auto_backup_enabled(Some(&value))?,
        Err(std::env::VarError::NotPresent) => auto_backup_enabled(None)?,
        Err(error) => return Err(anyhow!("invalid MEMORY_AUTO_BACKUP: {error}")),
    };

    let engine = EngineClient::start(model_path, db_path.clone()).await?;
    let backup_manager = backup_manager(auto_backup, Path::new(&db_path), BACKUP_INTERVAL)?;
    let service = MemoryServer::new(engine.clone())
        .serve(rmcp::transport::stdio())
        .await?;
    let scheduler =
        backup_manager.map(|manager| start_backup_scheduler(engine, manager, BACKUP_INTERVAL));
    let result = service.waiting().await;
    if let Some(scheduler) = scheduler {
        scheduler.abort();
        let _ = scheduler.await;
    }
    result?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_backup_configuration_is_strict_and_enabled_by_default() {
        assert!(auto_backup_enabled(None).unwrap());
        assert!(auto_backup_enabled(Some("true")).unwrap());
        assert!(!auto_backup_enabled(Some("false")).unwrap());
        assert!(auto_backup_enabled(Some("TRUE")).is_err());
        assert!(auto_backup_enabled(Some("")).is_err());
        assert!(
            backup_manager(false, Path::new(""), BACKUP_INTERVAL)
                .unwrap()
                .is_none()
        );
        assert!(backup_manager(true, Path::new(""), BACKUP_INTERVAL).is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn backup_schedule_waits_retries_and_stops_when_aborted() {
        let interval = Duration::from_secs(900);
        let (sender, mut receiver) = mpsc::unbounded_channel();
        let task = tokio::spawn(backup_schedule(interval, move || {
            let sender = sender.clone();
            async move {
                sender.send(()).unwrap();
                Err("simulated failure".to_string())
            }
        }));
        tokio::task::yield_now().await;
        tokio::time::advance(interval - Duration::from_secs(1)).await;
        assert!(receiver.try_recv().is_err());
        tokio::time::advance(Duration::from_secs(1)).await;
        receiver.recv().await.unwrap();
        tokio::time::advance(interval).await;
        receiver.recv().await.unwrap();
        task.abort();
        let _ = task.await;
        tokio::time::advance(interval).await;
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn l2_normalization_produces_a_unit_vector_and_rejects_invalid_values() {
        let mut embedding = vec![3.0, 4.0];
        l2_normalize(&mut embedding).unwrap();
        assert!((embedding[0] - 0.6).abs() < 1e-6);
        assert!((embedding[1] - 0.8).abs() < 1e-6);
        assert!((embedding.iter().map(|value| value * value).sum::<f32>() - 1.0).abs() < 1e-6);

        assert!(l2_normalize(&mut [0.0, 0.0]).is_err());
        assert!(l2_normalize(&mut [f32::NAN]).is_err());
    }

    #[test]
    fn schema_and_metadata_vector_rows_stay_synchronized() {
        let mut engine = MemoryEngine::for_test().unwrap();
        let embedding = test_embedding("schema memory");
        let id = engine
            .insert_memory("schema memory", Some("test"), &embedding)
            .unwrap();

        let metadata_count: i64 = engine
            .db
            .query_row("SELECT count(*) FROM memories WHERE id = ?1", [id], |row| {
                row.get(0)
            })
            .unwrap();
        let vector_count: i64 = engine
            .db
            .query_row(
                "SELECT count(*) FROM vec_memories WHERE memory_id = ?1",
                [id],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!((metadata_count, vector_count), (1, 1));

        assert!(engine.insert_memory("invalid", None, &[0.0; 2]).is_err());
        assert_eq!(
            engine
                .db
                .query_row("SELECT count(*) FROM memories", [], |row| row
                    .get::<_, i64>(0))
                .unwrap(),
            1
        );
        assert!(engine.forget(id).unwrap());
        assert_eq!(
            engine
                .db
                .query_row("SELECT count(*) FROM memories", [], |row| row
                    .get::<_, i64>(0))
                .unwrap(),
            0
        );
        assert_eq!(
            engine
                .db
                .query_row("SELECT count(*) FROM vec_memories", [], |row| {
                    row.get::<_, i64>(0)
                })
                .unwrap(),
            0
        );
    }

    #[tokio::test]
    async fn mcp_tool_handlers_remember_recall_and_forget_memories() {
        let engine = EngineClient::start_worker(MemoryEngine::for_test)
            .await
            .unwrap();
        let server = MemoryServer::new(engine);

        let remembered = server
            .remember(Parameters(RememberParams {
                content: "a persistent test memory".to_string(),
                tag: Some("test".to_string()),
            }))
            .await
            .unwrap();
        assert!(remembered.contains("id 1"));

        let recalled = server
            .recall(Parameters(RecallParams {
                query: "a persistent test memory".to_string(),
                limit: None,
            }))
            .await
            .unwrap();
        assert!(recalled.contains("a persistent test memory"));
        assert!(recalled.contains("tag: test"));

        let forgotten = server
            .forget(Parameters(ForgetParams { id: 1 }))
            .await
            .unwrap();
        assert!(forgotten.contains("Forgot memory 1"));

        let recalled_after_delete = server
            .recall(Parameters(RecallParams {
                query: "a persistent test memory".to_string(),
                limit: Some(5),
            }))
            .await
            .unwrap();
        assert_eq!(recalled_after_delete, "No matching memories found.");
    }

    #[test]
    fn mcp_router_exposes_exactly_the_three_memory_tools() {
        let router = MemoryServer::tool_router();
        let names = router
            .list_all()
            .into_iter()
            .map(|tool| tool.name.to_string())
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            names,
            ["remember", "recall", "forget"]
                .into_iter()
                .map(str::to_string)
                .collect()
        );
    }
}
