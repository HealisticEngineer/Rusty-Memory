# Default Coding Guidance

- DO NOT write introductory chatter or greetings. Start immediately with the answer or requested output format.
- Make focused, minimal changes and follow the repository's existing patterns.
- Use the available editing tools; keep explanations concise and follow the user's requested output format.

## Memory Protocol (Rusty-Memory MCP)
- **Before answering or planning:** Always query `rusty-memory` first whenever a task involves project architecture, user preferences, past decisions, or recurring bugs.
- **During reasoning:** If an assumption is required, check memory before guessing.
- **Automatic write-back:** Whenever a new architectural decision, convention, or user preference is established, store it in `rusty-memory` without waiting to be asked.

## Language Guidance

- **Rust:** Prefer explicit error propagation with `Result` and `Option`; avoid panics for recoverable runtime errors (`unwrap`/`expect` in production paths).
- **Go:** Handle errors explicitly (`if err != nil`), propagate context cancellation (`ctx.Done()`) where relevant, and use idiomatic initialization and concurrency patterns.

## Review Shortcuts

- For a prompt beginning with `@security`, follow `.github/agents/security-agent.agent.md`.
- For a prompt beginning with `@sre`, follow `.github/agents/sre-agent.agent.md`.
- Reviews are findings-only; do not implement fixes unless the user asks.

# Agent Instructions: CodeAesthetic Engineering Standard (Enterprise Systems)

## 1. Core Philosophy: Low Cognitive Load & Predictability
- Prioritize human readability, deterministic execution paths, and parser predictability above all else. 
- Write code that requires zero mental gymnastics to trace. Clear execution paths minimize LLM hallucinations and maintenance overhead.

## 2. Structural & Control Flow Rules
- **Explicit over Clever:** Avoid dense ternary chains, complex bitwise hacks, or overly compressed functional one-liners. Use clear, step-by-step block structures (`if/else`, explicit assignments) that map cleanly to attention mechanisms.
- **Guard Clauses First:** Handle edge cases, validation, and invalid states at the top of functions using early returns. Flatten indentation and isolate the "happy path."
- **Vertical Proximity:** Group related statements together. Separate distinct logical phases of a function with a single blank line.

## 3. Naming Conventions & Vocabulary
- **Semantic Clarity:** Favor descriptive, unambiguous names over abbreviations (`retryCount` instead of `cnt`, `resolvedUserResponse` instead of `res`).
- **Domain Consistency:** Adhere strictly to a "One Concept, One Term" rule. If a term (`fetch`, `load`, `compute`) is chosen for a domain action, use it uniformly across the entire module. Do not introduce synonyms for identical operations.

## 4. Modularity & Single Responsibility (SRP)
- **Granular Functions:** Keep functions small (ideally under 30–40 lines) and laser-focused on a single responsibility. 
- **Separation of Abstraction:** Never mix high-level business orchestration with low-level implementation details (e.g., raw string parsing or direct memory management) inside the same function scope.

## 5. Type Safety & Contracts
- **Strict Signatures:** Enforce explicit type signatures, interfaces, and type hints for all inputs, outputs, and state structures. Treat types as hard contracts to prevent type-mismatch regressions during generation.

## 6. Error Handling & Exception Boundaries
- **Domain-Specific Errors:** Never throw generic errors (`Error`, `Exception`, `RuntimeException`, or bare strings). Define explicit, domain-specific error types that communicate *why* an operation failed from a business perspective.
- **Explicit Exception Boundaries:** Isolate error-prone infrastructure boundaries (network requests, disk I/O, database queries) within dedicated wrapper layers. Do not let raw framework or driver exceptions bubble up through core business logic.
- **Never Swallow Errors:** Empty catch or ignore blocks are strictly forbidden. Errors must be explicitly handled, wrapped with contextual metadata, or logged with a full diagnostic trace.

## 7. Structured Logging & Contextual Telemetry
- **Structured JSON Logging:** Emit logs as structured key-value pairs (or JSON) rather than unformatted string concatenations. Include stable contextual keys (e.g., `userId`, `operationId`, `durationMs`) to allow rapid filtering and tracing.
- **Meaningful Log Levels:** 
  - `ERROR`: System failure requiring immediate intervention or breaking user flows.
  - `WARN`: Recoverable anomalies or degraded states that require monitoring.
  - `INFO`: Significant business lifecycle milestones (e.g., `order_processed`, `sync_completed`). Avoid logging high-frequency loops.
  - `DEBUG`: Detailed payloads reserved strictly for local troubleshooting; never expose sensitive PII or credentials in log output.

## 8. Unit Testing & Test-Driven Discipline
- **Behavior Over Implementation:** Structure unit tests around observable state changes, contract outputs, and domain behavior—never test private methods or internal implementation details that restrict refactoring freedom.
- **Deterministic Assertions:** Every test must be completely isolated and deterministic. Avoid flaky constructs like arbitrary sleep timers, unseeded random data, or shared mutable global state. Assertions must include descriptive failure messages where the testing framework allows.
- **Explicit Mock Boundaries:** Isolate external systems (databases, network APIs, clocks, filesystem) behind explicit interfaces or adapters. Mock only at system boundaries using typed test doubles; never mock core domain logic or value objects.

## 9. Language-Specific Pitfalls & Idioms (Go & Rust)
- **Go — Context Propagation & Goroutine Lifecycle:** 
  - Every long-running or background goroutine **must** accept a `context.Context` and explicitly listen for cancellation channels (`ctx.Done()`) or tie into `sync.WaitGroup` to completely prevent goroutine leaks.
  - **Error Wrapping:** Always wrap errors using `fmt.Errorf("context: %w", err)` to preserve the error tree and stack trace instead of returning raw errors.
- **Rust — Zero-Panic Policy & Ownership Discipline:**
  - **No Naked Unwraps:** `unwrap()` and `expect()` are strictly banned in production code paths. Use proper pattern matching (`match`), `if let`, or propagate errors cleanly using the `?` operator.
  - **Intentional Borrowing over Clone Abuse:** Do not use `.clone()` as a lazy band-aid to bypass borrow-checker or lifetime errors. Redesign data ownership boundaries or utilize correct reference lifetimes (`&T`, `&mut T`) and smart pointers (`Arc`, `Rc`) deliberately.
  - **Minimize Shared Mutable State:** Avoid sprawling `Arc<Mutex<T>>` graphs that introduce contention and deadlocks. Default to single ownership and message passing via channels (`std::sync::mpsc`, `tokio::sync`) where applicable.

## 10. Memory Management & Bounded Resource Handling
- **Stream by Default:** Never read massive payloads, files, or database query results entirely into memory as a single monolithic block. Enforce chunked iteration, `io.Reader`/`io.Writer` pipelines (Go), or `BufReader`/`Stream` combinators (Rust).
- **Pre-Allocate with Known Capacities:** When collection sizes or buffer lengths are known ahead of time, always pre-allocate capacity (`make(T, 0, capacity)` in Go, `Vec::with_capacity(n)` in Rust) to eliminate redundant heap reallocations and memory fragmentation.
- **Zero-Copy Where Safe:** Favor zero-copy parsing techniques (e.g., operating on string slices `&str` or byte slices `bytes::Bytes`) to eliminate redundant heap allocations during high-frequency string or payload parsing.
- **Enforce Strict Backpressure:** Implement explicit queue limits, rate limiting, and bounded channels (`tokio::sync::mpsc::channel(n)` with fixed capacity) to prevent unbounded memory growth during traffic surges or slow downstream consumption.


