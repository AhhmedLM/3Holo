//! Cross-platform asynchronous asset loading abstraction (In-Memory, Native FS, and Web `fetch`)
//! with revision tracking for live Hot-Reloading.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;

use holo3_core::{HoloError, Result};

/// Boxed future returned by [`AssetSource::load_bytes`].
pub type AssetFuture<'a> = Pin<Box<dyn Future<Output = Result<Vec<u8>>> + 'a>>;

/// Cross-platform asynchronous byte loader backing native disk I/O, web `fetch`, and in-memory bundles.
pub trait AssetSource {
    /// Asynchronously fetches raw bytes for logical asset `path`.
    fn load_bytes<'a>(&'a self, path: &'a str) -> AssetFuture<'a>;
}

/// In-memory virtual filesystem ideal for embedded assets, unit tests, and hot-reload overrides.
#[derive(Debug, Clone, Default)]
pub struct MemoryAssetSource {
    entries: HashMap<String, (u64, Vec<u8>)>,
}

impl MemoryAssetSource {
    /// Creates an empty in-memory asset store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or updates an asset payload, bumping its revision counter for hot-reload detection.
    pub fn insert(&mut self, path: impl Into<String>, bytes: Vec<u8>) -> u64 {
        let key = path.into();
        let next_rev = self
            .entries
            .get(&key)
            .map_or(1, |(rev, _)| rev.wrapping_add(1));
        self.entries.insert(key, (next_rev, bytes));
        next_rev
    }

    /// Returns the current revision number of `path`, if loaded.
    pub fn revision(&self, path: &str) -> Option<u64> {
        self.entries.get(path).map(|(rev, _)| *rev)
    }
}

impl AssetSource for MemoryAssetSource {
    fn load_bytes<'a>(&'a self, path: &'a str) -> AssetFuture<'a> {
        let res = self
            .entries
            .get(path)
            .map(|(_, data)| data.clone())
            .ok_or_else(|| HoloError::NotFound {
                kind: "Asset",
                name: path.to_owned(),
            });
        Box::pin(async move { res })
    }
}

/// Native filesystem asset source rooted at a base directory.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct FileAssetSource {
    root_dir: std::path::PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileAssetSource {
    /// Creates a filesystem asset loader reading relative to `root_dir`.
    pub fn new(root_dir: impl Into<std::path::PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl AssetSource for FileAssetSource {
    fn load_bytes<'a>(&'a self, path: &'a str) -> AssetFuture<'a> {
        let full_path = self.root_dir.join(path);
        Box::pin(async move {
            std::fs::read(&full_path).map_err(|e| HoloError::NotFound {
                kind: "FileAsset",
                name: format!("{} ({e})", full_path.display()),
            })
        })
    }
}

/// Browser `fetch()` asset source for `wasm32-unknown-unknown` web games.
#[cfg(target_arch = "wasm32")]
#[derive(Debug, Clone)]
pub struct WebFetchAssetSource {
    base_url: String,
}

#[cfg(target_arch = "wasm32")]
impl WebFetchAssetSource {
    /// Creates a browser `fetch` loader prepending `base_url` to relative asset paths.
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl AssetSource for WebFetchAssetSource {
    fn load_bytes<'a>(&'a self, path: &'a str) -> AssetFuture<'a> {
        use wasm_bindgen::JsCast;
        use wasm_bindgen_futures::JsFuture;

        let url = if self.base_url.is_empty() || path.starts_with("http") {
            path.to_owned()
        } else {
            format!(
                "{}/{}",
                self.base_url.trim_end_matches('/'),
                path.trim_start_matches('/')
            )
        };

        Box::pin(async move {
            let window = web_sys::window().ok_or_else(|| HoloError::NotFound {
                kind: "BrowserWindow",
                name: "window".to_owned(),
            })?;
            let resp_val = JsFuture::from(window.fetch_with_str(&url))
                .await
                .map_err(|e| HoloError::Serialization(format!("fetch({url}) failed: {e:?}")))?;
            let resp: web_sys::Response = resp_val
                .dyn_into()
                .map_err(|_| HoloError::Serialization("invalid fetch Response".to_owned()))?;
            if !resp.ok() {
                return Err(HoloError::NotFound {
                    kind: "WebAsset",
                    name: format!("{url} (HTTP {})", resp.status()),
                });
            }
            let buf_promise = resp.array_buffer().map_err(|e| {
                HoloError::Serialization(format!("response.arrayBuffer() failed: {e:?}"))
            })?;
            let buf_val = JsFuture::from(buf_promise).await.map_err(|e| {
                HoloError::Serialization(format!("arrayBuffer await failed: {e:?}"))
            })?;
            let array = js_sys::Uint8Array::new(&buf_val);
            Ok(array.to_vec())
        })
    }
}
