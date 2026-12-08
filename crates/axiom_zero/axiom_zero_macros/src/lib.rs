// SPDX-License-Identifier: MIT OR Apache-2.0

use core::fmt::Display;
use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::{ToTokens, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::visit::{self, Visit};
use syn::{
    Attribute, BinOp, Expr, ExprBinary, ExprCall, ExprIndex, ExprMethodCall, ExprUnsafe, Ident,
    ImplItemFn, Item, ItemFn, ItemImpl, ItemMod, Macro, Meta, Pat, PatIdent, Path, Token,
};

#[derive(Clone, Copy, Debug)]
struct AxiomZeroConfig {
    no_transcendentals: bool,
    no_sqrt: bool,
    no_unsafe: bool,
    strict_std: bool,
}

impl Default for AxiomZeroConfig {
    fn default() -> Self {
        let strict_math_default = cfg!(feature = "strict_math_by_default");
        Self {
            no_transcendentals: strict_math_default,
            no_sqrt: strict_math_default,
            no_unsafe: false,
            strict_std: false,
        }
    }
}

impl AxiomZeroConfig {
    fn parse(attr: TokenStream2) -> syn::Result<Self> {
        let mut cfg = Self::default();
        if attr.is_empty() {
            return Ok(cfg);
        }

        let parser = Punctuated::<Ident, Token![,]>::parse_terminated;
        let idents = syn::parse::Parser::parse2(parser, attr)?;
        for ident in idents {
            match ident.to_string().as_str() {
                "strict_math" => {
                    cfg.no_transcendentals = true;
                    cfg.no_sqrt = true;
                }
                "no_transcendentals" => {
                    cfg.no_transcendentals = true;
                }
                "no_sqrt" => {
                    cfg.no_sqrt = true;
                }
                "allow_math" => {
                    cfg.no_transcendentals = false;
                    cfg.no_sqrt = false;
                }
                "no_unsafe" => {
                    cfg.no_unsafe = true;
                }
                "strict_std" => {
                    cfg.strict_std = true;
                }
                "strict" => {
                    cfg.no_transcendentals = true;
                    cfg.no_sqrt = true;
                    cfg.no_unsafe = true;
                    cfg.strict_std = true;
                }
                other => {
                    return Err(syn::Error::new_spanned(
                        ident,
                        format!(
                            "Unknown `#[axiom_zero(...)]` profile flag `{}`. \
                             Supported flags: `strict_math`, `no_transcendentals`, `no_sqrt`, \
                             `allow_math`, `no_unsafe`, `strict_std`, `strict`.",
                            other
                        ),
                    ));
                }
            }
        }

        Ok(cfg)
    }
}

struct MatchesBody {
    expr: Expr,
    pat: Pat,
    guard: Option<Expr>,
}

impl Parse for MatchesBody {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let expr: Expr = input.parse()?;
        input.parse::<Token![,]>()?;
        let pat = Pat::parse_multi_with_leading_vert(input)?;
        let guard = if input.peek(Token![if]) {
            input.parse::<Token![if]>()?;
            Some(input.parse::<Expr>()?)
        } else {
            None
        };
        if input.peek(Token![,]) {
            input.parse::<Token![,]>()?;
        }
        Ok(Self { expr, pat, guard })
    }
}

struct AxiomZeroVisitor {
    config: AxiomZeroConfig,
    error: Option<syn::Error>,
}

impl AxiomZeroVisitor {
    fn new(config: AxiomZeroConfig) -> Self {
        Self {
            config,
            error: None,
        }
    }

    fn push_error(&mut self, node: &impl ToTokens, msg: impl Display) {
        let err = syn::Error::new_spanned(node, msg);
        match &mut self.error {
            Some(existing) => existing.combine(err),
            None => self.error = Some(err),
        }
    }

    fn has_test_attr(attrs: &[Attribute]) -> bool {
        for attr in attrs {
            if let Some(last) = attr.path().segments.last() {
                let ident = last.ident.to_string();
                if ident == "test" {
                    return true;
                }
                if ident == "cfg"
                    && let Meta::List(list) = &attr.meta
                {
                    let raw: String = list
                        .tokens
                        .to_string()
                        .chars()
                        .filter(|c| !c.is_whitespace())
                        .collect();
                    if raw == "test" {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn is_transcendental(name: &str) -> bool {
        matches!(
            name,
            "exp"
                | "exp2"
                | "exp_m1"
                | "ln"
                | "ln_1p"
                | "log"
                | "log2"
                | "log10"
                | "sin"
                | "cos"
                | "tan"
                | "sin_cos"
                | "sinh"
                | "cosh"
                | "tanh"
                | "asin"
                | "acos"
                | "atan"
                | "atan2"
                | "asinh"
                | "acosh"
                | "atanh"
                | "powf"
                | "cbrt"
                | "hypot"
        )
    }

    fn check_terminating_call(&mut self, call: &ExprCall, path: &Path) {
        let segs: Vec<String> = path
            .segments
            .iter()
            .map(|seg| seg.ident.to_string())
            .collect();

        let Some(last) = segs.last() else {
            return;
        };

        let is_bare_terminating =
            segs.len() == 1 && matches!(last.as_str(), "abort" | "exit" | "panic_any" | "_exit");
        let is_qualified_terminating = segs.len() >= 2
            && matches!(
                (segs[segs.len() - 2].as_str(), last.as_str()),
                ("process", "exit")
                    | ("process", "abort")
                    | ("intrinsics", "abort")
                    | ("panic", "panic_any")
                    | ("panicking", "panic")
                    | ("panicking", "begin_panic")
                    | ("libc", "abort")
                    | ("libc", "exit")
                    | ("libc", "_exit")
            );

        if is_bare_terminating || is_qualified_terminating {
            self.push_error(
                call,
                "[E009] AxiomZero Violation: Process termination or raw panic call \
                 (`abort`/`exit`/`panic_any`) violates non-annihilating totality. \
                 Return a boundary `Presence<T>` or transition via `Attractor::absorb_perturbation`.",
            );
        }
    }
}

impl<'ast> Visit<'ast> for AxiomZeroVisitor {
    fn visit_item_mod(&mut self, node: &'ast ItemMod) {
        if Self::has_test_attr(&node.attrs) {
            return;
        }
        visit::visit_item_mod(self, node);
    }

    fn visit_item_fn(&mut self, node: &'ast ItemFn) {
        if Self::has_test_attr(&node.attrs) {
            return;
        }
        if self.config.no_unsafe
            && let syn::Safety::Unsafe(unsafe_kw) = &node.sig.safety
        {
            self.push_error(
                unsafe_kw,
                "[E014] AxiomZero Violation (`no_unsafe`): `unsafe fn` is forbidden under the \
                 `no_unsafe` / `strict` profile.",
            );
        }
        visit::visit_item_fn(self, node);
    }

    fn visit_impl_item_fn(&mut self, node: &'ast ImplItemFn) {
        if Self::has_test_attr(&node.attrs) {
            return;
        }
        if self.config.no_unsafe
            && let syn::Safety::Unsafe(unsafe_kw) = &node.sig.safety
        {
            self.push_error(
                unsafe_kw,
                "[E014] AxiomZero Violation (`no_unsafe`): `unsafe fn` method is forbidden under the \
                 `no_unsafe` / `strict` profile.",
            );
        }
        visit::visit_impl_item_fn(self, node);
    }

    fn visit_item_impl(&mut self, node: &'ast ItemImpl) {
        if Self::has_test_attr(&node.attrs) {
            return;
        }
        if self.config.no_unsafe
            && let Some(unsafe_kw) = &node.unsafety
        {
            self.push_error(
                unsafe_kw,
                "[E014] AxiomZero Violation (`no_unsafe`): `unsafe impl` is forbidden under the \
                 `no_unsafe` / `strict` profile.",
            );
        }
        visit::visit_item_impl(self, node);
    }

    fn visit_expr_unsafe(&mut self, node: &'ast ExprUnsafe) {
        if self.config.no_unsafe {
            self.push_error(
                node,
                "[E014] AxiomZero Violation (`no_unsafe`): `unsafe { ... }` block is forbidden under \
                 the `no_unsafe` / `strict` profile.",
            );
        }
        visit::visit_expr_unsafe(self, node);
    }

    // 1. Detect destructive or assertion macro invocations and inspect macro bodies
    fn visit_macro(&mut self, node: &'ast Macro) {
        if let Some(last_seg) = node.path.segments.last() {
            let name = last_seg.ident.to_string();
            match name.as_str() {
                "panic" => {
                    self.push_error(
                        node,
                        "[E001] AxiomZero Violation: `panic!` invokes state annihilation. \
                         Replace with orbital relaxation (`Attractor::absorb_perturbation`) \
                         or return a boundary-guarded `Presence<T>`.",
                    );
                }
                "todo" => {
                    self.push_error(
                        node,
                        "[E002] AxiomZero Violation: `todo!` introduces an incomplete execution \
                         path. Complete all relational invariants prior to compilation.",
                    );
                }
                "unimplemented" => {
                    self.push_error(
                        node,
                        "[E003] AxiomZero Violation: `unimplemented!` introduces an incomplete \
                         execution path capable of runtime collapse.",
                    );
                }
                "unreachable" => {
                    self.push_error(
                        node,
                        "[E004] AxiomZero Violation: `unreachable!` crashes if control flow \
                         encounters an unexpected state. Map edge conditions into an explicit boundary.",
                    );
                }
                "assert"
                | "assert_eq"
                | "assert_ne"
                | "debug_assert"
                | "debug_assert_eq"
                | "debug_assert_ne"
                | "assert_matches" => {
                    self.push_error(
                        node,
                        "[E008] AxiomZero Violation: `assert!` / `debug_assert!` / `assert_matches!` \
                         invokes conditional panic. Use `RelationalIdentity::measure` or return a boundary `Presence<T>`.",
                    );
                }
                _ => {}
            }

            if matches!(
                name.as_str(),
                "vec"
                    | "format"
                    | "format_args"
                    | "print"
                    | "println"
                    | "eprint"
                    | "eprintln"
                    | "write"
                    | "writeln"
                    | "dbg"
            ) {
                if let Ok(exprs) = node.parse_body_with(
                    Punctuated::<Expr, Token![,]>::parse_terminated,
                ) {
                    for expr in &exprs {
                        self.visit_expr(expr);
                    }
                } else if let Ok(exprs) = node.parse_body_with(
                    Punctuated::<Expr, Token![;]>::parse_terminated,
                ) {
                    for expr in &exprs {
                        self.visit_expr(expr);
                    }
                }
            } else if matches!(name.as_str(), "matches" | "assert_matches")
                && let Ok(body) = node.parse_body::<MatchesBody>()
            {
                self.visit_expr(&body.expr);
                self.visit_pat(&body.pat);
                if let Some(guard) = &body.guard {
                    self.visit_expr(guard);
                }
            }
        }
        visit::visit_macro(self, node);
    }

    // 2. Detect unsafe unwrapping, indexing/div trait methods, math profiles, and panicking std methods
    fn visit_expr_method_call(&mut self, node: &'ast ExprMethodCall) {
        let method_name = node.method.to_string();
        match method_name.as_str() {
            "unwrap" | "unwrap_err" | "unwrap_unchecked" => {
                self.push_error(
                    &node.method,
                    "[E005] AxiomZero Violation: `.unwrap()` / `.unwrap_err()` / `.unwrap_unchecked()` \
                     permits thread collapse or UB on None/Err. Use `Presence<T>` or `.unwrap_or(...)` / `.resolve(...)`.",
                );
            }
            "expect" | "expect_err" => {
                self.push_error(
                    &node.method,
                    "[E006] AxiomZero Violation: `.expect()` / `.expect_err()` permits thread \
                     collapse on None/Err. Replace with `Presence::boundary(default)` or `.unwrap_or(...)`.",
                );
            }
            "index" | "index_mut" => {
                self.push_error(
                    &node.method,
                    "[E010] AxiomZero Violation: `.index()` / `.index_mut()` can panic on \
                     out-of-bounds access. Use `total_get`, `total_set`, `mask_get`, or `TotalSliceExt`.",
                );
            }
            "div" | "div_assign" | "rem" | "rem_assign" => {
                self.push_error(
                    &node.method,
                    "[E011] AxiomZero Violation: Method-form `.div()` / `.rem()` can trap on zero \
                     or produce NaN/Inf. Use `total_div_*` or `total_rem_*`.",
                );
            }
            "sqrt" if self.config.no_sqrt => {
                self.push_error(
                    &node.method,
                    "[E013] AxiomZero Violation (`no_sqrt` / `strict_math`): Floating-point `.sqrt()` \
                     is forbidden. Use deterministic `axiom_zero::sqrt_newton_f32`, \
                     `axiom_zero::inv_sqrt_newton_f32`, or `axiom_zero::inv_sqrt_newton_2step_f32`.",
                );
            }
            m if self.config.no_transcendentals && Self::is_transcendental(m) => {
                self.push_error(
                    &node.method,
                    format!(
                        "[E012] AxiomZero Violation (`no_transcendentals` / `strict_math`): \
                         Transcendental method `.{}()` is forbidden. Use bounded rational or \
                         algebraic operators.",
                        method_name
                    ),
                );
            }
            m if self.config.no_unsafe && m.ends_with("_unchecked") => {
                self.push_error(
                    &node.method,
                    format!(
                        "[E014] AxiomZero Violation (`no_unsafe`): Unchecked method `.{}()` \
                         bypasses safety invariants and can cause UB.",
                        method_name
                    ),
                );
            }
            "split_at"
            | "split_at_mut"
            | "swap_remove"
            | "chunks"
            | "chunks_mut"
            | "chunks_exact"
            | "chunks_exact_mut"
            | "rchunks"
            | "rchunks_mut"
            | "windows"
            | "borrow_mut" => {
                self.push_error(
                    &node.method,
                    format!(
                        "[E015] AxiomZero Violation: Method `.{}()` can panic at runtime on \
                         out-of-bounds index, zero chunk size, or dynamic borrow conflict. \
                         Use `axiom_zero::total_split_at`, `.chunks_exact` / `.split_at_checked`, \
                         or `.try_borrow_mut()`.",
                        method_name
                    ),
                );
            }
            "clamp" if self.config.strict_std => {
                self.push_error(
                    &node.method,
                    "[E015] AxiomZero Violation (`strict_std`): `.clamp(lo, hi)` panics when \
                     `lo > hi` or bounds are `NaN`. Use `axiom_zero::total_clamp_f32` or \
                     `axiom_zero::total_clamp_f64`.",
                );
            }
            "copy_from_slice" if self.config.strict_std => {
                self.push_error(
                    &node.method,
                    "[E015] AxiomZero Violation (`strict_std`): `.copy_from_slice()` panics when \
                     slice lengths differ. Use `axiom_zero::total_copy_slice`.",
                );
            }
            "swap" if self.config.strict_std => {
                self.push_error(
                    &node.method,
                    "[E015] AxiomZero Violation (`strict_std`): `.swap(a, b)` panics on \
                     out-of-bounds indices. Use `axiom_zero::total_swap`.",
                );
            }
            _ => {}
        }
        visit::visit_expr_method_call(self, node);
    }

    // 3. Detect terminating calls (`std::process::exit`, `abort`, etc.)
    fn visit_expr_call(&mut self, node: &'ast ExprCall) {
        if let Expr::Path(expr_path) = &*node.func {
            self.check_terminating_call(node, &expr_path.path);
        }
        visit::visit_expr_call(self, node);
    }

    // 4. Detect unchecked slice/array indexing `container[idx]`
    fn visit_expr_index(&mut self, node: &'ast ExprIndex) {
        self.push_error(
            node,
            "[E010] AxiomZero Violation: Raw indexing `container[index]` can panic on out-of-bounds access. \
             Use `total_get`, `mask_get`, `TotalSliceExt::total_get`, or `Attractor::get_phase_state`.",
        );
        visit::visit_expr_index(self, node);
    }

    // 5. Detect unchecked division `/` and modulo `%`
    fn visit_expr_binary(&mut self, node: &'ast ExprBinary) {
        if matches!(
            node.op,
            BinOp::Div(_) | BinOp::DivAssign(_) | BinOp::Rem(_) | BinOp::RemAssign(_)
        ) {
            self.push_error(
                node,
                "[E011] AxiomZero Violation: Unchecked division (`/`, `/=`) or modulo (`%`, `%=`) \
                 can trap on zero or produce NaN/Inf. Use `total_div_usize`, `total_rem_nonzero`, \
                 `total_div_f32`, or `total_div_unit_shifted_f32`.",
            );
        }
        visit::visit_expr_binary(self, node);
    }

    // 6. Detect `None` (`Option::None` or bare `None`) and forbidden UFCS/unchecked paths
    fn visit_path(&mut self, node: &'ast Path) {
        if let Some(last_seg) = node.segments.last() {
            let last_name = last_seg.ident.to_string();

            if last_name == "None" {
                let is_bare_none = node.segments.len() == 1;
                let is_option_none = node.segments.len() >= 2
                    && node.segments[node.segments.len() - 2].ident == "Option";
                if is_bare_none || is_option_none {
                    self.push_error(
                        node,
                        "[E007] AxiomZero Violation: Reference to `None` (`Option::None`) attempts \
                         to instantiate void (Ø). Use `Presence::boundary(default)` or concrete fallback tokens.",
                    );
                }
            }

            if self.config.no_unsafe
                && (last_name.ends_with("_unchecked")
                    || matches!(last_name.as_str(), "transmute" | "transmute_copy"))
                && last_name != "unwrap_unchecked"
            {
                self.push_error(
                    node,
                    format!(
                        "[E014] AxiomZero Violation (`no_unsafe`): Unchecked or transmuting primitive \
                         `{}` is forbidden under the `no_unsafe` / `strict` profile.",
                        last_name
                    ),
                );
            }

            if node.segments.len() >= 2 {
                let segs: Vec<String> = node
                    .segments
                    .iter()
                    .map(|seg| seg.ident.to_string())
                    .collect();
                let last = segs[segs.len() - 1].as_str();
                let prev = segs[segs.len() - 2].as_str();

                if self.config.no_transcendentals && Self::is_transcendental(last) {
                    self.push_error(
                        node,
                        format!(
                            "[E012] AxiomZero Violation (`no_transcendentals` / `strict_math`): \
                             Transcendental function `{}` is forbidden. Use bounded rational or \
                             algebraic operators.",
                            last
                        ),
                    );
                } else if self.config.no_sqrt && last == "sqrt" {
                    self.push_error(
                        node,
                        "[E013] AxiomZero Violation (`no_sqrt` / `strict_math`): Floating-point \
                         `sqrt` UFCS path is forbidden. Use `axiom_zero::sqrt_newton_f32`, \
                         `axiom_zero::inv_sqrt_newton_f32`, or `axiom_zero::inv_sqrt_newton_2step_f32`.",
                    );
                } else if matches!(last, "unwrap" | "unwrap_err" | "unwrap_unchecked") {
                    self.push_error(
                        node,
                        "[E005] AxiomZero Violation: `.unwrap()` / `Option::unwrap` / `Result::unwrap` \
                         permits thread collapse or UB on None/Err. Use `Presence<T>` or `.unwrap_or(...)` / `.resolve(...)`.",
                    );
                } else if matches!(last, "expect" | "expect_err") {
                    self.push_error(
                        node,
                        "[E006] AxiomZero Violation: `.expect()` / `Option::expect` / `Result::expect` \
                         permits thread collapse on None/Err. Replace with `Presence::boundary(default)` or `.unwrap_or(...)`.",
                    );
                } else if matches!(
                    (prev, last),
                    ("Div", "div")
                        | ("DivAssign", "div_assign")
                        | ("Rem", "rem")
                        | ("RemAssign", "rem_assign")
                ) {
                    self.push_error(
                        node,
                        "[E011] AxiomZero Violation: Trait division or modulo (`Div::div`, `Rem::rem`) \
                         can trap on zero or produce NaN/Inf. Use `total_div_*` or `total_rem_*`.",
                    );
                } else if matches!((prev, last), ("Index", "index") | ("IndexMut", "index_mut")) {
                    self.push_error(
                        node,
                        "[E010] AxiomZero Violation: Trait indexing (`Index::index`, `IndexMut::index_mut`) \
                         can panic on out-of-bounds access. Use `total_get`, `mask_get`, `TotalSliceExt::total_get`, \
                         or `Attractor::get_phase_state`.",
                    );
                }
            }
        }
        visit::visit_path(self, node);
    }

    fn visit_pat_ident(&mut self, node: &'ast PatIdent) {
        if node.ident == "None" {
            self.push_error(
                node,
                "[E007] AxiomZero Violation: Pattern matching `None` references void (Ø). \
                 Use `Presence<T>` or wildcard fallback `_ => ...`.",
            );
        }
        visit::visit_pat_ident(self, node);
    }
}

fn validate_tokens(attr: TokenStream2, item: TokenStream2) -> syn::Result<TokenStream2> {
    let config = AxiomZeroConfig::parse(attr)?;
    let parsed_item: Item = syn::parse2(item)?;

    let mut visitor = AxiomZeroVisitor::new(config);
    visit::visit_item(&mut visitor, &parsed_item);

    if let Some(err) = visitor.error {
        return Err(err);
    }

    Ok(quote! {
        #parsed_item
    })
}

/// Compile-time enforcement attribute implementing Axiom-Zero Constructive Totality rules:
/// `[E001]`–`[E015]`.
///
/// ## Profiles
/// - `#[axiom_zero]` (default): enforces core totality (`[E001]`–`[E011]` + core `[E015]`).
/// - `#[axiom_zero(strict_math)]` (or `no_transcendentals`, `no_sqrt`): also enforces `[E012]`/`[E013]`.
/// - `#[axiom_zero(no_unsafe)]`: also enforces `[E014]` (`unsafe` blocks/fns/impls, `*_unchecked`, `transmute`).
/// - `#[axiom_zero(strict_std)]`: also flags `.clamp()`, `.copy_from_slice()`, `.swap()` (`[E015]`).
/// - `#[axiom_zero(strict)]`: enables all checks (`strict_math` + `no_unsafe` + `strict_std`).
/// - `#[axiom_zero(allow_math)]`: disables `[E012]`/`[E013]` locally when `strict_math_by_default` is active.
///
/// Test functions (`#[test]`) and test modules (`#[cfg(test)]`) are exempted.
#[proc_macro_attribute]
pub fn axiom_zero(attr: TokenStream, item: TokenStream) -> TokenStream {
    match validate_tokens(attr.into(), item.into()) {
        Ok(tokens) => TokenStream::from(tokens),
        Err(err) => TokenStream::from(err.to_compile_error()),
    }
}

#[cfg(test)]
mod tests {
    use super::validate_tokens;
    use quote::quote;

    fn assert_err_contains(attr: proc_macro2::TokenStream, item: proc_macro2::TokenStream, needle: &str) {
        let err = validate_tokens(attr, item).expect_err("expected validation failure");
        let msg = err.to_string();
        assert!(
            msg.contains(needle),
            "expected error containing `{needle}`, got:\n{msg}"
        );
    }

    #[test]
    fn rejects_e001_through_e011_and_e015() {
        assert_err_contains(quote!(), quote!(fn f() { panic!("x"); }), "[E001]");
        assert_err_contains(quote!(), quote!(fn f() { todo!(); }), "[E002]");
        assert_err_contains(quote!(), quote!(fn f() { unimplemented!(); }), "[E003]");
        assert_err_contains(quote!(), quote!(fn f() { unreachable!(); }), "[E004]");
        assert_err_contains(quote!(), quote!(fn f(x: Option<i32>) -> i32 { x.unwrap() }), "[E005]");
        assert_err_contains(quote!(), quote!(fn f(x: Option<i32>) -> i32 { Option::unwrap(x) }), "[E005]");
        assert_err_contains(quote!(), quote!(fn f(x: Option<i32>) -> i32 { x.expect("m") }), "[E006]");
        assert_err_contains(quote!(), quote!(fn f() -> Option<i32> { None }), "[E007]");
        assert_err_contains(quote!(), quote!(fn f() -> Option<i32> { Option::None }), "[E007]");
        assert_err_contains(
            quote!(),
            quote!(fn f(x: Option<i32>) -> i32 { match x { Some(v) => v, None => 0 } }),
            "[E007]",
        );
        assert_err_contains(quote!(), quote!(fn f(x: i32) { assert!(x > 0); }), "[E008]");
        assert_err_contains(quote!(), quote!(fn f(x: Option<i32>) { assert_matches!(x, Some(_)); }), "[E008]");
        assert_err_contains(quote!(), quote!(fn f() { std::process::abort(); }), "[E009]");
        assert_err_contains(quote!(), quote!(fn f(xs: &[i32]) -> i32 { xs[0] }), "[E010]");
        assert_err_contains(quote!(), quote!(fn f(xs: &[i32]) -> &i32 { xs.index(0) }), "[E010]");
        assert_err_contains(quote!(), quote!(fn f(a: usize, b: usize) -> usize { a / b }), "[E011]");
        assert_err_contains(quote!(), quote!(fn f(a: usize, b: usize) -> usize { a.div(b) }), "[E011]");
        assert_err_contains(quote!(), quote!(fn f(xs: &[u8]) { let _ = xs.split_at(1); }), "[E015]");
        assert_err_contains(quote!(), quote!(fn f(xs: &[u8]) { let _ = xs.chunks(2); }), "[E015]");
        assert_err_contains(quote!(), quote!(fn f(c: &core::cell::RefCell<i32>) { let _ = c.borrow_mut(); }), "[E015]");
    }

    #[test]
    fn catches_macro_body_bypasses() {
        assert_err_contains(quote!(), quote!(fn f(a: usize, b: usize) { let _ = vec![0; a / b]; }), "[E011]");
        assert_err_contains(quote!(), quote!(fn f(a: usize, b: usize) { let _ = dbg!(a / b); }), "[E011]");
        assert_err_contains(quote!(), quote!(fn f(x: Option<i32>) -> bool { matches!(x, None) }), "[E007]");
    }

    #[test]
    fn default_allows_user_enum_none_and_math_and_clamp() {
        let ok = quote! {
            fn f(m: MyMode, x: f32) -> f32 {
                let _ = MyMode::None;
                let _ = m;
                let s = unsafe { x.clamp(0.0, 1.0).sin().sqrt() };
                s
            }
        };
        if !cfg!(feature = "strict_math_by_default") {
            assert!(validate_tokens(quote!(), ok).is_ok());
        } else {
            assert!(validate_tokens(quote!(allow_math), ok).is_ok());
        }
    }

    #[test]
    fn profile_flags_enforce_e012_e013_e014_e015() {
        assert_err_contains(quote!(strict_math), quote!(fn f(x: f32) -> f32 { x.sin() }), "[E012]");
        assert_err_contains(quote!(no_transcendentals), quote!(fn f(x: f32) -> f32 { f32::exp(x) }), "[E012]");
        assert_err_contains(quote!(strict_math), quote!(fn f(x: f32) -> f32 { x.sqrt() }), "[E013]");
        assert_err_contains(quote!(no_sqrt), quote!(fn f(x: f32) -> f32 { f32::sqrt(x) }), "[E013]");
        assert_err_contains(quote!(no_unsafe), quote!(unsafe fn f() {}), "[E014]");
        assert_err_contains(quote!(no_unsafe), quote!(fn f() { unsafe { core::hint::unreachable_unchecked() }; }), "[E014]");
        assert_err_contains(quote!(no_unsafe), quote!(fn f(xs: &[u8]) -> u8 { *xs.get_unchecked(0) }), "[E014]");
        assert_err_contains(quote!(no_unsafe), quote!(fn f(x: u32) -> f32 { core::mem::transmute(x) }), "[E014]");
        assert_err_contains(quote!(strict_std), quote!(fn f(x: f32) -> f32 { x.clamp(0.0, 1.0) }), "[E015]");
        assert_err_contains(quote!(strict_std), quote!(fn f(d: &mut [u8], s: &[u8]) { d.copy_from_slice(s); }), "[E015]");
        assert_err_contains(quote!(strict_std), quote!(fn f(d: &mut [u8]) { d.swap(0, 1); }), "[E015]");

        // `strict` aggregates multiple errors in one pass
        let err = validate_tokens(
            quote!(strict),
            quote!(
                fn f(x: f32, xs: &mut [f32]) -> f32 {
                    unsafe { xs.swap(0, 1); }
                    x.sin().sqrt().clamp(0.0, 1.0)
                }
            ),
        )
        .expect_err("expected strict aggregate errors");
        let combined = err.to_compile_error().to_string();
        assert!(combined.contains("[E012]"));
        assert!(combined.contains("[E013]"));
        assert!(combined.contains("[E014]"));
        assert!(combined.contains("[E015]"));
    }

    #[test]
    fn allow_math_overrides_strict_math_and_unknown_flag_errors() {
        assert!(
            validate_tokens(
                quote!(strict_math, allow_math),
                quote!(fn f(x: f32) -> f32 { x.sin().sqrt() })
            )
            .is_ok()
        );
        let unknown = validate_tokens(quote!(bogus_flag), quote!(fn f() {}))
            .expect_err("expected unknown flag error");
        assert!(unknown.to_string().contains("Unknown `#[axiom_zero(...)]` profile flag"));
    }

    #[test]
    fn preserves_test_exemptions_and_distinct_spans() {
        let test_mod = quote! {
            mod m {
                #[test]
                fn t() {
                    panic!("allowed in tests");
                }
                #[cfg(test)]
                mod inner {
                    fn helper() {
                        let _ = None::<i32>;
                    }
                }
            }
        };
        assert!(validate_tokens(quote!(strict), test_mod).is_ok());

        // Span check: the emitted compile_error! token stream contains separate errors for distinct spans
        let err = validate_tokens(
            quote!(),
            quote! {
                fn multi(xs: &[i32], b: usize) -> i32 {
                    let y = xs[0];
                    y / (b as i32)
                }
            },
        )
        .expect_err("expected multiple errors");
        let count = err.into_iter().count();
        assert_eq!(count, 2, "expected two distinct spanned syn::Error items");
    }
}
