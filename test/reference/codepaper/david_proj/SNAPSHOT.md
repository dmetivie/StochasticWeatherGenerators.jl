# Snapshot of `david_proj` (HMM_Spatial_codepaper)

Copied from `HMM_Spatial_codepaper/Simulation_study_bootstrap/david_proj` (CP, read-only) at
2026-11-27T23:08:48Z (UTC). Decision D41 of `docs/design/09-stage-c-plan.md`.

- CP `HEAD`: `2be5b2ae3a4be2342817a5875033da69ba95ec40` (main), which merges `1f782e0` and whose
  `david_proj` tree equals `1f782e0`'s.
- `git status --short` of CP at the copy time:

  ```
   M Simulation_study_bootstrap/david_proj/gaussian_field.jl
   M Simulation_study_bootstrap/david_proj/simulation_study.jl
  ?? Simulation_study_bootstrap/david_proj/ecad_data.jl
  ?? Simulation_study_bootstrap/david_proj/fit_real_data.jl
  ```

## Why a mixed snapshot

`fit_real_data.jl` and `ecad_data.jl` are in no commit of CP, and the performance-improved
`gaussian_field.jl` (active pair sets, lines 111-126, 192-212 and 257-268) is not committed
either. So:

- `rain_margins.jl`, `Project.toml`, `Manifest.toml` and `gaussian_field_1f782e0.jl` come from
  `git show 1f782e0:Simulation_study_bootstrap/david_proj/<file>`;
- `gaussian_field.jl`, `fit_real_data.jl` and `ecad_data.jl` are byte copies of the CP working
  tree, taken together. `gaussian_field.jl` is the version the SWG mirrors follow. Its sums are
  bit-identical to `gaussian_field_1f782e0.jl`'s, because the active-pair version only skips
  terms that are exactly zero;
- SWG mirror headers cite `HMM_Spatial_codepaper 1f782e0 + working tree, snapshot <sha256 prefix>`.

The driver `../make_codepaper.jl` re-hashes these files at run time and writes the hashes to
`fixtures/meta.json`.

## SHA-256

| File | Origin | SHA-256 of the origin | SHA-256 of this file |
|---|---|---|---|
| `rain_margins.jl` | `git show 1f782e0` | `dc1466aab0d7364a2141dc9874844826d29041c7e1d9529c18fd43603baef91d` | same |
| `gaussian_field_1f782e0.jl` | `git show 1f782e0` | `43fa79fe3d9eafbc618be04266c1f84afb198e92f14bc76adc489b6bf0073308` | same |
| `gaussian_field.jl` | CP working tree | `e4d83d739c4cb1fa83aa0510da0df195a4b9742271640b2101fa086c74e516b0` | same |
| `fit_real_data.jl` | CP working tree (untracked) | `aa2451837cc3da1c377068e5fedea5b0f2b5a5b47f76af1a18a11b3f4a4448b3` | same |
| `ecad_data.jl` | CP working tree (untracked) | `5e8683a7155533d7204353ef5f30b40365caaa2120df412bbbfbba1d6144fa21` | same |
| `Project.toml` | `git show 1f782e0` | `4b0e503d208a10b73dacd15d254b2c763224893d1538d01f96f41755e6495179` | `0b2a3b240913f7e68a2d1de6fdaf627f9959176acae10eb9a99191c784dac901` |
| `Manifest.toml` | `git show 1f782e0` | `e01081f0d11d0cd43c1939ba30fc0b2985da706783a393f8239bc45a4508cff2` | `44523687e32bc08c1f28696c8d4898c2e9ced6bfc69892e94678bebd0d14a0f7` |

`Project.toml` and `Manifest.toml` differ from their origins on purpose:

- `[sources]`: the legacy SWG 1.4.0 comes from this repository,
  `{url = "../../../..", rev = "bb4d8bf397798ca89659d5ccb43c5c11616081c8"}`, which is the same tree
  (`a79270e7f3c95171a788ae32b52d2813fd2a261e`) as the GitHub `master` the origin resolved;
- `JSON` and `SHA` are added, for the driver (`Pkg.add(...; preserve = Pkg.PRESERVE_ALL)`, so no
  other package changes; the only other new Manifest entry is `StructUtils`, a dependency of JSON).

The files are marked `-text` in `../.gitattributes`, so their bytes (LF) survive a checkout with
`core.autocrlf = true` and match the hashes above.

## Update rule

If the CP working-tree files change, re-copy `gaussian_field.jl`, `fit_real_data.jl` and
`ecad_data.jl` together and update this file and the SWG mirrors' headers.
