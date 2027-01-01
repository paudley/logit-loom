// SPDX-License-Identifier: MIT OR Apache-2.0

//! Recorded message and source of every public error of this crate.
//!
//! Callers match on these texts and walk these source chains, so both are part
//! of the public contract.

use std::error::Error as StdError;

use logit_loom_tokenizer::{PoolError, TokenizationError};

fn shows(error: &dyn StdError, message: &str, source: Option<&str>) {
    assert_eq!(error.to_string(), message);
    assert_eq!(
        error.source().map(ToString::to_string).as_deref(),
        source,
        "source of {message}"
    );
}

#[test]
fn tokenizer_errors_keep_their_text() {
    let detail = || "detail".to_owned();
    for (error, message) in [
        (TokenizationError::Cancelled, "tokenization cancelled"),
        (
            TokenizationError::Bound {
                field: "source",
                limit: 8,
            },
            "source exceeds its bound 8",
        ),
        (
            TokenizationError::Invalid(detail()),
            "invalid tokenization data: detail",
        ),
        (
            TokenizationError::Identity(detail()),
            "unable to derive tokenization identity: detail",
        ),
        (
            TokenizationError::Operator(detail()),
            "tokenizer operator failed: detail",
        ),
    ] {
        shows(&error, message, None);
    }
}

#[test]
fn pool_errors_keep_their_text() {
    for (error, message) in [
        (
            PoolError::InvalidConfig,
            "dedicated pool configuration is outside public bounds",
        ),
        (PoolError::QueueFull, "dedicated pool queue is full"),
        (PoolError::Closed, "dedicated pool is closed"),
        (
            PoolError::ThreadSpawn,
            "dedicated pool worker creation failed",
        ),
        (PoolError::TaskPanicked, "dedicated pool task panicked"),
        (
            PoolError::WorkerLost,
            "dedicated pool worker ended before result delivery",
        ),
    ] {
        shows(&error, message, None);
    }
}
