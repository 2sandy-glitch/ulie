// SPDX-License-Identifier: Apache-2.0
//! A lower bound for the number of tokens of a text, found without tokenizing it.
//!
//! Every byte value has a weight, chosen so that no entry of the vocabulary weighs more than 1:
//! 1 / (length of the longest entry that holds the byte). BPE cuts a text into entries that
//! together spell all of it, so a text has at least as many tokens as it weighs.

use tokenizers::tokenizer::{OffsetReferential, OffsetType};
use tokenizers::{ModelWrapper, PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer};

/// The weight 1. Weights are rounded down, so the weight of a text is never too high.
const ONE: u64 = 1 << 32;

pub struct MinTokens {
    weight: [u64; 256],
}

impl MinTokens {
    /// None for a tokenizer that may leave text out, or put any length of text into one token.
    pub fn new(tok: &Tokenizer) -> Option<MinTokens> {
        // Truncation leaves out the end. Models other than BPE have one token for unknown words.
        let (None, ModelWrapper::BPE(bpe)) = (tok.get_truncation(), tok.get_model()) else {
            return None;
        };
        // With a prefix or suffix on word parts, the entry "a" does not mean that "##a" is one.
        if [&bpe.continuing_subword_prefix, &bpe.end_of_word_suffix]
            .iter()
            .any(|s| s.as_ref().is_some_and(|s| !s.is_empty()))
        {
            return None;
        }
        let mut byte_level = false;
        let mut space = ' ';
        for step in steps(tok.get_pre_tokenizer()) {
            match step {
                PreTokenizerWrapper::ByteLevel(_) if !byte_level => byte_level = true,
                PreTokenizerWrapper::Metaspace(m) if !byte_level && space == ' ' => {
                    space = m.get_replacement();
                }
                PreTokenizerWrapper::Digits(_) => {}
                PreTokenizerWrapper::Split(s)
                    if !matches!(s.behavior, SplitDelimiterBehavior::Removed) => {}
                _ => return None,
            }
        }

        let vocab = bpe.get_vocab();
        let mut longest = [0u64; 256];
        let mut add = |entry: &[u8]| {
            for &b in entry {
                longest[b as usize] = longest[b as usize].max(entry.len() as u64);
            }
        };
        if byte_level {
            let alphabet = byte_alphabet();
            let mut byte_of = [None; 0x200];
            for (b, &c) in alphabet.iter().enumerate() {
                byte_of[c as usize] = Some(b as u8);
            }
            for entry in vocab.keys() {
                // An entry with a character outside the alphabet is never used.
                let bytes = entry.chars().map(|c| byte_of.get(c as usize).copied().flatten());
                if let Some(bytes) = bytes.collect::<Option<Vec<u8>>>() {
                    add(&bytes);
                }
            }
            // BPE drops a byte that has no entry of its own.
            for (b, c) in alphabet.iter().enumerate() {
                if !vocab.contains_key(&c.to_string()) {
                    longest[b] = 0;
                }
            }
        } else {
            // Without an entry for every byte, BPE drops unknown characters or joins them.
            let every_byte = (0..=u8::MAX).all(|b| vocab.contains_key(&format!("<{b:#04X}>")));
            if !bpe.byte_fallback || !every_byte {
                return None;
            }
            vocab.keys().for_each(|entry| add(entry.as_bytes()));
            longest = longest.map(|n| n.max(1)); // a byte in no entry becomes its "<0x0A>"
        }
        let mut weight = longest.map(|n| ONE.checked_div(n).unwrap_or(0));
        weight[usize::from(b' ')] = space.to_string().bytes().map(|b| weight[b as usize]).sum();
        Some(MinTokens { weight })
    }

    /// The bound for `text`, without the tokens that a post-processor adds.
    pub fn count(&self, tok: &Tokenizer, text: &str) -> usize {
        // The tokenizer's own first step: it cuts out the added tokens and normalizes the rest.
        let parts = tok.get_added_vocabulary().extract_and_normalize(tok.get_normalizer(), text);
        let mut total = 0;
        for (part, _, tokens) in parts.get_splits(OffsetReferential::Normalized, OffsetType::None) {
            total += match tokens {
                Some(tokens) => tokens.len() as u64 * ONE,
                None => part.bytes().map(|b| self.weight[b as usize]).sum(),
            };
        }
        total.div_ceil(ONE) as usize
    }
}

/// A pre-tokenizer as a flat list of steps.
fn steps(p: Option<&PreTokenizerWrapper>) -> Vec<&PreTokenizerWrapper> {
    match p {
        Some(PreTokenizerWrapper::Sequence(s)) => {
            s.as_ref().iter().flat_map(|p| steps(Some(p))).collect()
        }
        other => other.into_iter().collect(),
    }
}

/// The characters that stand for the bytes 0 to 255 in a byte-level vocabulary (GPT-2): a
/// printable Latin-1 byte is its own character, the others are U+0100, U+0101, ...
fn byte_alphabet() -> [char; 256] {
    let mut others = '\u{100}'..;
    std::array::from_fn(|b| match b as u8 {
        b @ (0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) => char::from(b),
        _ => others.next().unwrap_or_default(),
    })
}
