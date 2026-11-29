import Lake
open Lake DSL

package «helios_theory»

-- Same Mathlib pin as ../frhm_LEAN (v4.31.0-rc1), so the two projects share a cache.
require "leanprover-community" / "mathlib" @ git "v4.31.0-rc1"

@[default_target]
lean_lib «HeliosTheory» where
  globs := #[.andSubmodules `HeliosTheory]
