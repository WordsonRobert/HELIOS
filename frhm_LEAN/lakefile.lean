import Lake
open Lake DSL

package «helios_lean»

require "leanprover-community" / "mathlib" @ git "v4.31.0-rc1"

lean_lib «HeliosLean» where
  globs := #[.andSubmodules `HeliosLean]
