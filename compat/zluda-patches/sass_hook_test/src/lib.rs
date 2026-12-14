// Compiles ZLUDA's zluda/src/impl/sass_translator.rs and profile.rs on their own so their tests run
// without HIP.
#![allow(dead_code)]
#[path = "../../vosen_ZLUDA/zluda/src/impl/sass_translator.rs"]
pub mod sass_translator;
#[path = "../../vosen_ZLUDA/zluda/src/impl/profile.rs"]
pub mod profile;
