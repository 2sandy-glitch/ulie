// SPDX-License-Identifier: Apache-2.0
//! Checks on the source of a chat template before it is compiled.
//!
//! The parser, the constant folding, the code generator and the drop of the syntax tree of
//! minijinja 3.1.0 recurse once per operator of an expression and once per `elif`
//! (upstream issues 1074 and 1107), and folding is quadratic in the length of a chain. The parser
//! limits only brackets and nested blocks (150). So the two chains are limited here, on the tokens.

use minijinja::machinery::{tokenize, Token};
use minijinja::syntax::SyntaxConfig;

/// The largest of 240 templates of popular models has 33,887 bytes.
pub const MAX_SOURCE_BYTES: usize = 64 * 1024;
/// Tokens on one path of the syntax tree: those since the last comma or colon, added up over the
/// open brackets.
pub const MAX_EXPRESSION_PATH: usize = 500;
/// The largest number in the same 240 templates is 37.
pub const MAX_ELIF: usize = 500;

/// Returns what is wrong, or None. A source with a syntax error passes: the parser reports it.
pub fn check(source: &str, syntax: &SyntaxConfig) -> Option<String> {
    if source.len() > MAX_SOURCE_BYTES {
        return Some(format!(
            "the source has {} bytes, the limit is {MAX_SOURCE_BYTES} bytes",
            source.len()
        ));
    }
    let mut open: Vec<usize> = Vec::new(); // path length before each open bracket
    let mut path = 0usize;
    let mut elifs = 0usize;
    for token in tokenize(source, false, syntax.clone()) {
        let Ok((token, span)) = token else { return None };
        path += 1;
        match token {
            Token::VariableStart | Token::BlockStart | Token::TemplateData(_) => {
                open.clear();
                path = 0;
            }
            Token::ParenOpen | Token::BracketOpen | Token::BraceOpen => open.push(path),
            Token::ParenClose | Token::BracketClose | Token::BraceClose => {
                path = open.pop().unwrap_or(0) + 1;
            }
            Token::Comma | Token::Colon => path = open.last().copied().unwrap_or(0),
            Token::Ident("elif") => {
                elifs += 1;
                if elifs > MAX_ELIF {
                    return Some(format!("more than {MAX_ELIF} elif branches"));
                }
            }
            _ => {}
        }
        if path > MAX_EXPRESSION_PATH {
            return Some(format!(
                "the expression in line {} has more than {MAX_EXPRESSION_PATH} operators and \
                 operands in one chain",
                span.start_line
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{check, MAX_ELIF, MAX_EXPRESSION_PATH, MAX_SOURCE_BYTES};
    use minijinja::syntax::SyntaxConfig;

    fn refused(source: &str) -> bool {
        check(source, &SyntaxConfig::default()).is_some()
    }

    #[test]
    fn size() {
        assert!(!refused(&"x".repeat(MAX_SOURCE_BYTES)));
        assert!(refused(&"x".repeat(MAX_SOURCE_BYTES + 1)));
    }

    #[test]
    fn a_chain_counts_through_brackets() {
        let half = "-".repeat(MAX_EXPRESSION_PATH / 2 + 1);
        assert!(!refused(&format!("{{{{ {half}1 }}}}")));
        assert!(refused(&format!("{{{{ {half}({half}1) }}}}")));
        assert!(refused(&format!("{{{{ f(2, {{'a': [{half}(1, {half}1)]}}) }}}}")));
        // Side by side they are not nested.
        assert!(!refused(&format!("{{{{ [{half}1, {half}1, {half}1] }}}}{{{{ {half}1 }}}}")));
        // After a bracket the chain goes on.
        assert!(refused(&format!("{{{{ x{} }}}}", "(1, 2)".repeat(MAX_EXPRESSION_PATH))));
    }

    #[test]
    fn long_lists_and_plain_text_are_no_chain() {
        assert!(!refused(&format!("{{% set d = {{{}}} %}}", "'a': 'b', ".repeat(3000))));
        assert!(!refused(&"a - b + c ".repeat(3000)));
        assert!(!refused(&"{% set x = 1 %}".repeat(3000)));
        assert!(!refused(&format!("{{% raw %}}{{{{ {} }}}}{{% endraw %}}", "- ".repeat(3000))));
    }

    #[test]
    fn elif() {
        let source = |n| format!("{{% if a %}}{}{{% endif %}}", "{% elif b %}".repeat(n));
        assert!(!refused(&source(MAX_ELIF)));
        assert!(refused(&source(MAX_ELIF + 1)));
    }
}
