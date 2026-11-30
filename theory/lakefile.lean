import Lake
open Lake DSL

-- One Lean project for all of HELIOS's theory.
-- Toolchain leanprover/lean4:v4.31.0-rc1, Mathlib tag v4.31.0-rc1 (identical pin for both libraries).
package «helios_theory»

require "leanprover-community" / "mathlib" @ git "v4.31.0-rc1"

/-- Main theory: Fisher algebra, FRHM metric, symmetry nulls, dynamics, optimisation, design. -/
@[default_target]
lean_lib «HeliosTheory» where
  globs := #[.andSubmodules `HeliosTheory]

/-- Gate-G7 formalisation (formerly the separate `frhm_LEAN/` project): a Hermitian δH commuting
with the observable set is a real multiple of the identity (global energy shift). See LEGACY_G7.md. -/
@[default_target]
lean_lib «HeliosLean» where
  globs := #[.andSubmodules `HeliosLean]
