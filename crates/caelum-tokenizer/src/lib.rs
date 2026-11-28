//! BPE / SentencePiece tokenizer (with Thai-safe streaming UTF-8 decoding),
//! chat templates, and JSON-constrained grammar masking.

// Pre-existing style lints from the Rust 1.100 clippy set; keep tokenizer code stable.
#![allow(
    clippy::redundant_closure,
    clippy::collapsible_if,
    clippy::unnecessary_sort_by,
    clippy::unnecessary_map_or,
    clippy::useless_conversion
)]

pub mod bpe;
pub mod chat;
pub mod grammar;
pub mod schema;

pub use bpe::{StreamDecoder, Tokenizer, TokenizerKind};
pub use chat::{ChatMessage, ChatRole, ChatTemplate};
pub use grammar::JsonGrammar;
pub use schema::{JsonSchema, LogitGrammar, SchemaGrammar};
