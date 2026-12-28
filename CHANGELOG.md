# CHANGELOG

<!-- version list -->

## v2.25.7 (2026-12-28)

### Bug Fixes

- **tools**: Give two files written in the same millisecond different names
  ([`564a498`](https://github.com/gioelemo/EngiAI/commit/564a498d7bbc994f9122d690f944219595eb1b22))


## v2.25.6 (2026-12-28)

### Bug Fixes

- **tools**: Stop four quiet fallbacks to default values
  ([`a9db83c`](https://github.com/gioelemo/EngiAI/commit/a9db83c3bf1e3b515cb66fd4e0f0f3c5fadad8b6))


## v2.25.5 (2026-12-28)

### Bug Fixes

- **docker**: Use the papers folder set in .env
  ([`81d3b83`](https://github.com/gioelemo/EngiAI/commit/81d3b83c3f8ec35a930c6d9c41b5e3e07294d41d))


## v2.25.4 (2026-12-27)

### Bug Fixes

- **tools**: Log the traceback when a tool catches an unexpected error
  ([`c15189b`](https://github.com/gioelemo/EngiAI/commit/c15189ba0dc43151b368d43bdcd65c7fc61656d1))

- **tools**: Stop substituting another model or repeating a tool call
  ([`9e7426e`](https://github.com/gioelemo/EngiAI/commit/9e7426efed0053d9d7df852a16caf7f6ef41a3f2))


## v2.25.3 (2026-12-27)

### Bug Fixes

- **ui**: Report an unreachable database instead of switching to SQLite
  ([`730f664`](https://github.com/gioelemo/EngiAI/commit/730f664ce201dd8c3976d4c4ca8555214a04bcaf))


## v2.25.2 (2026-12-27)

### Bug Fixes

- **benchmarks**: Require dataset_row when validating prompts
  ([`14f5462`](https://github.com/gioelemo/EngiAI/commit/14f546220ca30df67c96237a750e76e5fc9468e0))


## v2.25.1 (2026-12-27)

### Bug Fixes

- **benchmarks**: Score designs against the prompt's dataset row
  ([`f810179`](https://github.com/gioelemo/EngiAI/commit/f810179bf2b3ed1b99b1d0d06542cdad2ea374e0))


## v2.25.0 (2026-12-26)

### Features

- **ui**: Show the CAD part cards as st.card
  ([`f057a19`](https://github.com/gioelemo/EngiAI/commit/f057a19ef5502f4742df78c2b0517a0929e7aed1))


## v2.24.0 (2026-12-26)

### Features

- **benchmarks**: Add a single-agent baseline without the supervisor
  ([`3da0081`](https://github.com/gioelemo/EngiAI/commit/3da0081578aaaed0f46b38a4e274d2b8128a6c0c))


## v2.23.0 (2026-12-08)


## v2.22.0 (2026-12-08)

### Bug Fixes

- **benchmarks**: Restore two swapped designs before rescoring
  ([`7816e5f`](https://github.com/gioelemo/EngiAI/commit/7816e5f52e5bdf8d89616c26ae58ce0c75e427c9))

- **plots**: Compare designs with the reference row they were prompted with
  ([`746a5b1`](https://github.com/gioelemo/EngiAI/commit/746a5b1d17fb272b1cd2e81425b38bb9a046f504))

- **scoring**: Leave watertightness out of design quality
  ([`112dc3f`](https://github.com/gioelemo/EngiAI/commit/112dc3f1aebddef2e4176e985a5f9d173b0bd4fc))

### Features

- **benchmarks**: Rescore stored workflow trials offline
  ([`534067d`](https://github.com/gioelemo/EngiAI/commit/534067deab448f75c492bba1cf82dcbdb20eda3a))


## v2.21.5 (2026-12-08)

### Bug Fixes

- **hpc**: Stop mailing a hard-coded address from generated job scripts
  ([`ea42985`](https://github.com/gioelemo/EngiAI/commit/ea429855452f0ddcdd10233572913611582caf4f))


## v2.21.4 (2026-11-24)

### Bug Fixes

- **training-code**: Keep the dryrun's wandb staging inside its tempdir
  ([`89c3fba`](https://github.com/gioelemo/EngiAI/commit/89c3fba9c3d74220c666d0ac5347b37422e0eaeb))


## v2.21.3 (2026-11-23)

### Bug Fixes

- **chat**: Say when the model declined to answer or was cut off
  ([`f5e4aa6`](https://github.com/gioelemo/EngiAI/commit/f5e4aa60a6c0428a23d857ab1182917a9038b42c))


## v2.21.2 (2026-11-23)

### Bug Fixes

- **voice**: Keep Gemini text-to-speech on the v1beta API
  ([`78bf8a9`](https://github.com/gioelemo/EngiAI/commit/78bf8a905942306f3d3a44b73425b8732e239c23))


## v2.21.1 (2026-11-10)

### Bug Fixes

- **engineering**: Say where beams2d's forcedist puts the load
  ([`f2b22e3`](https://github.com/gioelemo/EngiAI/commit/f2b22e39d89e872880b3a62c3a7aa35a860a6567))


## v2.21.0 (2026-11-10)

### Features

- **cad**: Anchor thermoelastic2d designs at their supports and loads
  ([`f2ac325`](https://github.com/gioelemo/EngiAI/commit/f2ac3252b63b7c7510434ad88576136c5324aa42))


## v2.20.0 (2026-11-09)

### Features

- **cad**: Add holes, pads and bosses to optimized 2D designs
  ([`5e2b4e3`](https://github.com/gioelemo/EngiAI/commit/5e2b4e3ab3c48c4e69c66d264d22e27019a05050))


## v2.19.1 (2026-11-09)

### Bug Fixes

- **stl**: Stop filling a void that holds an island
  ([`2fc4685`](https://github.com/gioelemo/EngiAI/commit/2fc468588fd1057651437970dd553f7456766eef))


## v2.19.0 (2026-11-08)

### Features

- **cad**: Export the part log as CSV for studies
  ([`c98a227`](https://github.com/gioelemo/EngiAI/commit/c98a227453000d576bd4b6ebcb1ea5dc64d88036))


## v2.18.0 (2026-11-08)

### Features

- **cad**: Let the agent's part changes wait for your approval
  ([`01990c5`](https://github.com/gioelemo/EngiAI/commit/01990c5cd0bc144807fbd99c6fdb3339f98a22d6))


## v2.17.0 (2026-11-08)

### Features

- **cad**: Change a part's dimensions in its card, with undo and history
  ([`443dad8`](https://github.com/gioelemo/EngiAI/commit/443dad8345607c1405fecc1f6d3ceaec7e1da029))


## v2.16.1 (2026-11-08)

### Bug Fixes

- **cad**: Show part cards again when a conversation is reopened
  ([`6f87630`](https://github.com/gioelemo/EngiAI/commit/6f876300af397621acdf6bdd2a349003798b5927))


## v2.16.0 (2026-11-08)

### Features

- **cad**: Design and edit parametric parts in the chat
  ([`76fd2e2`](https://github.com/gioelemo/EngiAI/commit/76fd2e278bb7b348c1cd23e30cf889247348762d))


## v2.15.0 (2026-11-08)

### Features

- **fea**: Check a thresholded design's stiffness independently
  ([`f497ef0`](https://github.com/gioelemo/EngiAI/commit/f497ef00af9e3decdc8157b4abc2dd722da4127d))


## v2.14.0 (2026-11-08)

### Features

- **cad**: Export designs as STEP solids for CAD
  ([`d89aa41`](https://github.com/gioelemo/EngiAI/commit/d89aa41bdf248a6363ab8b7fe33ce63f2197f4b7))


## v2.13.11 (2026-11-07)

### Bug Fixes

- **stl**: Print 2D designs over whole pixels and the right way up
  ([`943afa4`](https://github.com/gioelemo/EngiAI/commit/943afa475bf03689ea25e85b84cd4953bfc1b559))


## v2.13.10 (2026-11-07)

### Bug Fixes

- Stop logging voice transcripts, and auto-save SLURM scripts once
  ([`51cfb19`](https://github.com/gioelemo/EngiAI/commit/51cfb19dd170f1d634a8c9480e305abe36238e09))


## v2.13.9 (2026-11-07)

### Bug Fixes

- Keep each browser session's SSH login to itself
  ([`66998f3`](https://github.com/gioelemo/EngiAI/commit/66998f343ed396cf370392cd7ad9fa40ba291e1c))


## v2.13.8 (2026-11-07)

### Bug Fixes

- Open home from /home instead of a page-not-found dialog
  ([`d85dc1d`](https://github.com/gioelemo/EngiAI/commit/d85dc1dbcac2d4afa21a49f492a60df9955b5c9e))


## v2.13.7 (2026-11-07)

### Bug Fixes

- Show the confirmations that the rerun after them discarded
  ([`03fbbcc`](https://github.com/gioelemo/EngiAI/commit/03fbbcc876f892324e9249995755b5b348f808b9))


## v2.13.6 (2026-11-04)

### Bug Fixes

- **tools**: Sample photonics2d through ml_gan_inference again
  ([`ffc7ddb`](https://github.com/gioelemo/EngiAI/commit/ffc7ddba75ddeca3dc01aecc36b73cad40ea7b25))


## v2.13.5 (2026-11-04)

### Bug Fixes

- **ui**: Stop reporting a failed job status check as a finished job
  ([`e6f8882`](https://github.com/gioelemo/EngiAI/commit/e6f88822fd9031897ac604137f981b9d9ca9f9ff))


## v2.13.4 (2026-11-04)

### Bug Fixes

- **tools**: Draw the dryrun's image grid once, not after every batch
  ([`9e8db8f`](https://github.com/gioelemo/EngiAI/commit/9e8db8fcb38dc225e51115bc889e0991c2bafef8))


## v2.13.3 (2026-11-03)

### Bug Fixes

- **docker**: Publish postgres and mmore on loopback by default
  ([`b069824`](https://github.com/gioelemo/EngiAI/commit/b069824626020b086b382c38bbc4a18ca2eb5f57))

- **docker**: Publish the compose postgres on host port 5433
  ([`4338eb3`](https://github.com/gioelemo/EngiAI/commit/4338eb3df88c4b07a26f5d1758df600ee90d30e3))


## v2.13.2 (2026-11-03)

### Bug Fixes

- **prusa**: Publish the mcp server on loopback by default
  ([`f3fbbd7`](https://github.com/gioelemo/EngiAI/commit/f3fbbd7b51aa531752ccae19a735bf56d64fd318))

- **prusa**: Tell the agent about its slicing and print tools
  ([`b53d6db`](https://github.com/gioelemo/EngiAI/commit/b53d6dbb08dc693d1e1250802c6cd41181750b63))


## v2.13.1 (2026-11-03)

### Bug Fixes

- **benchmarks**: Let validate_prompts read and accept generated prompts
  ([`a34db1d`](https://github.com/gioelemo/EngiAI/commit/a34db1df899fe1bfca9936cd72053347cc9b5389))

- **voice**: Default elevenlabs stt to a speech-to-text model
  ([`204f1d5`](https://github.com/gioelemo/EngiAI/commit/204f1d529a304deb96d341c31eba8d8a390fdd55))


## v2.13.0 (2026-11-01)

### Features

- **agents**: Tell agents they may answer with a Mermaid diagram
  ([`9bebcb7`](https://github.com/gioelemo/EngiAI/commit/9bebcb782e33f1bef903bc8fc5a57b34d7d4a50f))

- **ui**: Adjust the 3D viewer's look from a popover beside each model
  ([`324b5ff`](https://github.com/gioelemo/EngiAI/commit/324b5fff706660c8b30964fa35b7adeb704e82be))

- **ui**: Show SLURM job states as badges in the job monitor
  ([`21ce1fd`](https://github.com/gioelemo/EngiAI/commit/21ce1fdd891419109d17b4d40a100734b4423d57))

- **ui**: Show suggested next steps as pills
  ([`814bf01`](https://github.com/gioelemo/EngiAI/commit/814bf01d03239939d517a11de6c573ead57a6978))


## v2.12.0 (2026-10-31)

### Bug Fixes

- **types**: Let mypy skip altair, which the CI job does not install
  ([`90095f0`](https://github.com/gioelemo/EngiAI/commit/90095f0f36945cb0f34a6d62d01545ae0731e307))

- **ui**: Show the released version in Settings' About section
  ([`db72abe`](https://github.com/gioelemo/EngiAI/commit/db72abeb8c2d67091f6947ea742843b31f0220a6))

### Features

- **ui**: Chart each optimization's convergence under its answer
  ([`3e1e49e`](https://github.com/gioelemo/EngiAI/commit/3e1e49eab5152520a4b1dd7cbdc0dd43fb1fa129))


## v2.11.0 (2026-10-31)

### Features

- **ui**: Rate answers with thumbs up or down
  ([`3467498`](https://github.com/gioelemo/EngiAI/commit/34674984cc03f3320a1fb03dff13dfc2aa70a709))


## v2.10.0 (2026-10-31)

### Features

- **ui**: Replace the sidebar's pin and delete buttons with a chat menu
  ([`e45a026`](https://github.com/gioelemo/EngiAI/commit/e45a02609b924c3b791db7f3e2f261d225854843))


## v2.9.0 (2026-10-31)

### Features

- **engibench**: Add thermoelastic3d to the design tools
  ([`6323f25`](https://github.com/gioelemo/EngiAI/commit/6323f253669e1a6c91166d5cdba01e9028fd3529))


## v2.8.0 (2026-10-31)

### Features

- **engibench**: Add beams3d and 3D STL export
  ([`d169681`](https://github.com/gioelemo/EngiAI/commit/d1696811c37686d5f28d125db53b7f8cfe9968a3))


## v2.7.0 (2026-10-31)

### Features

- **engibench**: Add thermoelastic2d to the design tools
  ([`c7eb1b0`](https://github.com/gioelemo/EngiAI/commit/c7eb1b01746d0fc4f4c0ff5dbb0310623bc94378))


## v2.6.2 (2026-10-31)

### Bug Fixes

- **search**: Replace the disabled Google fallback engine with Startpage
  ([`029a3ee`](https://github.com/gioelemo/EngiAI/commit/029a3eeeb208c54104c9795ec872af53e7497f93))


## v2.6.1 (2026-10-27)

### Bug Fixes

- **ui**: Remove dead sidebar CSS and make a disabled delete look disabled
  ([`22466fd`](https://github.com/gioelemo/EngiAI/commit/22466fda1f15393df74beffcbdae62920a377951))


## v2.6.0 (2026-10-27)

### Features

- **ui**: Draw the activity panel as a connected timeline
  ([`2f73dbf`](https://github.com/gioelemo/EngiAI/commit/2f73dbf5a8ed6d02c782437b192303b2c1943d01))


## v2.5.0 (2026-10-27)

### Features

- **ui**: Search chats while typing; stop the job monitor rerunning the page
  ([`b2c12f0`](https://github.com/gioelemo/EngiAI/commit/b2c12f050f478bd2dccb20aa6ca51102862106ac))


## v2.4.0 (2026-10-26)

### Features

- **ui**: Validate Settings values in the browser before they are saved
  ([`9961d74`](https://github.com/gioelemo/EngiAI/commit/9961d745964e81d66df01987beb5460f9ec23e70))


## v2.3.0 (2026-10-26)

### Features

- **ui**: Group the sidebar chat list by date and make it searchable
  ([`e9207c4`](https://github.com/gioelemo/EngiAI/commit/e9207c4945a6db739e430214428828fe827d3689))


## v2.2.0 (2026-10-26)

### Features

- **ui**: Make the sidebar model picker readable
  ([`c4a24c6`](https://github.com/gioelemo/EngiAI/commit/c4a24c6009035aeb51d11a8b199996c537dcd77f))


## v2.1.0 (2026-10-26)

### Bug Fixes

- **agents**: End the turn when a delegated agent asks the user
  ([`c6309b8`](https://github.com/gioelemo/EngiAI/commit/c6309b810f91ef7e66d1f93db893a10556065568))

### Features

- **ui**: Show what the agent is doing while it runs
  ([`982f79e`](https://github.com/gioelemo/EngiAI/commit/982f79e2a78a9d824b5d21dbe9e24934faff066f))


## v2.0.1 (2026-10-25)

### Bug Fixes

- **docs**: Keep the docs version in step with releases
  ([`c12b6e6`](https://github.com/gioelemo/EngiAI/commit/c12b6e6f8542e9281a9d32cb6c66468fb540199c))


## v2.0.0 (2026-10-25)

### Bug Fixes

- Add excalidraw submodule to mypy ignore_missing_imports
  ([`476a593`](https://github.com/gioelemo/EngiAI/commit/476a593b84ff0384a92400fbc018857d11869eb7))

- Add missing dep to pyproject.toml
  ([`1f31f8f`](https://github.com/gioelemo/EngiAI/commit/1f31f8f6e314f76c9ba3934d41a453e3699d0647))

- Add missing import
  ([`dd8c667`](https://github.com/gioelemo/EngiAI/commit/dd8c66719633f8adb3d243aa900aa3c8f304ff33))

- Add missing package
  ([`ea815ca`](https://github.com/gioelemo/EngiAI/commit/ea815ca1a3c0177ad01b664067d425230c60a1ab))

- Add missing space
  ([`1e9b107`](https://github.com/gioelemo/EngiAI/commit/1e9b107d72b35d13bed02db468f065c09ce9caa0))

- Add time estimates
  ([`3562271`](https://github.com/gioelemo/EngiAI/commit/356227187642d47e43cf58249c81447eaaed82cb))

- Add type ignore for runtime-only prusa_mcp import
  ([`8df5d5e`](https://github.com/gioelemo/EngiAI/commit/8df5d5ee19611f3e5f9490df03e5a8839ed3fe44))

- Address copilot suggestions
  ([`fd12a75`](https://github.com/gioelemo/EngiAI/commit/fd12a754330d59f53dafe7f4fd528a98caf9fad9))

- Align pyright config with EngiBench and resolve all type errors
  ([`2160520`](https://github.com/gioelemo/EngiAI/commit/2160520da76763fb8da8fecbb0b058351fba2dae))

- Appease ruff in build_arxiv
  ([`6dc4fe0`](https://github.com/gioelemo/EngiAI/commit/6dc4fe076c9872ea46799ff1539c74b6975ab6c9))

- Autoscroll work
  ([`fb5d4f8`](https://github.com/gioelemo/EngiAI/commit/fb5d4f8098d8400a8f4c95d5708f850ff1bd8521))

- Clarification for cluster python version
  ([`f3a1714`](https://github.com/gioelemo/EngiAI/commit/f3a171419e485fff14920d3cd54a4bf513f63e3c))

- Command
  ([`7087b26`](https://github.com/gioelemo/EngiAI/commit/7087b2670137383835882b3db3927d1892c20bdf))

- Copilot issues
  ([`dad53a3`](https://github.com/gioelemo/EngiAI/commit/dad53a3b691a631726b8aace14b5b521dcf78cbe))

- Copilot issues
  ([`6a86eb6`](https://github.com/gioelemo/EngiAI/commit/6a86eb687e918af2b6ea4ce0b93ae5519bca6b59))

- Copilot suggestions
  ([`54d4d08`](https://github.com/gioelemo/EngiAI/commit/54d4d08c7724a93402b76f4ce4f446d7703a196b))

- Copilot suggestions
  ([`e12d313`](https://github.com/gioelemo/EngiAI/commit/e12d313134b3d4f657108fe92d04c07753154af3))

- Copilot suggestions
  ([`7aa83b4`](https://github.com/gioelemo/EngiAI/commit/7aa83b425b67bcd00061cbcef427d72dea8a3f9b))

- Drop the shebang that broke the pre-commit hook
  ([`28ebbd5`](https://github.com/gioelemo/EngiAI/commit/28ebbd5d9f2ba8d75722fb0b078b96bc60de1a6d))

- Exclude excalidraw submodule from mypy
  ([`bc5dd5b`](https://github.com/gioelemo/EngiAI/commit/bc5dd5be72b60c87bd9bcb7dbf5a7a4e75b85840))

- Give mypy a name to annotate in recount_conversation_messages
  ([`3419258`](https://github.com/gioelemo/EngiAI/commit/3419258e35e780e0b700407e633b1e3d9e153386))

- Google model generate correct shprt title
  ([`aa11c23`](https://github.com/gioelemo/EngiAI/commit/aa11c2376206fa68bfa200da49aa52a97bae642a))

- Improve HPC setup for demo
  ([`2aa21f1`](https://github.com/gioelemo/EngiAI/commit/2aa21f1963f7eed9261ce2d1bd200edf5de9da51))

- Improve raw score table
  ([`614929f`](https://github.com/gioelemo/EngiAI/commit/614929f86e344c3a68f0f0ef876b2486dda8bfe2))

- Improve reference
  ([`5268ccf`](https://github.com/gioelemo/EngiAI/commit/5268ccfbdca48311c775115d293ec731236e78db))

- Improve year
  ([`7932b09`](https://github.com/gioelemo/EngiAI/commit/7932b09581f88682acb4dfe24a986609d5594e9b))

- Index + table script
  ([`113f101`](https://github.com/gioelemo/EngiAI/commit/113f10179e992999555459d8d08afabf58083910))

- Job monitor session credentials
  ([`5dbcae8`](https://github.com/gioelemo/EngiAI/commit/5dbcae8c0a7c36fbc7c8028962e7ccb5bda9ad6e))

- Move type ignore to from-line for multi-line import
  ([`1b0eb73`](https://github.com/gioelemo/EngiAI/commit/1b0eb73b556772c54eb5718a60cd9d791aecdbf1))

- Remove pylance warning
  ([`52c722e`](https://github.com/gioelemo/EngiAI/commit/52c722e6a214d9717cbc240c98d2926f7724ca05))

- Remove unused import
  ([`b283654`](https://github.com/gioelemo/EngiAI/commit/b28365495ae73f1e4372d0ed2d6fe884bb8abbe0))

- Resolve pyright CI failures for optional member access and missing modules
  ([`de13596`](https://github.com/gioelemo/EngiAI/commit/de13596cfc4e2a489093a4afc0a122e264cc2c2f))

- Resolve the flow-diagram output path from __file__
  ([`cee22e6`](https://github.com/gioelemo/EngiAI/commit/cee22e65e382716982f5dae5d53de0e2902fe8e7))

- Ruff
  ([`29864e7`](https://github.com/gioelemo/EngiAI/commit/29864e7af8d91de9bcf21439c8d5314920e07b33))

- Ruff
  ([`2803722`](https://github.com/gioelemo/EngiAI/commit/28037225648d225f7f4ecf19f2929f8d8ecf5d0f))

- Ruff
  ([`22d11fe`](https://github.com/gioelemo/EngiAI/commit/22d11fe736c43ad66df2d6977d955af0e0893bbb))

- Ruff
  ([`12e6cdf`](https://github.com/gioelemo/EngiAI/commit/12e6cdf6c346a357835831dc2bf5fe01467e1391))

- Ruff
  ([`a716586`](https://github.com/gioelemo/EngiAI/commit/a716586432d51a730b8e0f25ed1364a330bcdee4))

- Ruff
  ([`1c70cf7`](https://github.com/gioelemo/EngiAI/commit/1c70cf797462c4496c06cce082484d6967869e54))

- Ruff
  ([`c0962a2`](https://github.com/gioelemo/EngiAI/commit/c0962a2eec2a339b4ba45f1ad80e68f2f0cad09e))

- Ruff
  ([`d6573c1`](https://github.com/gioelemo/EngiAI/commit/d6573c15e2220e2dc29dafadfbfe2f64c7f27920))

- Satisfy broker CI checks ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- Supervisor-finish-final-response
  ([`9c80a41`](https://github.com/gioelemo/EngiAI/commit/9c80a4183b0d4d2403cf186ed231d2728a7c2460))

- Support for e2e tests on CI
  ([`63e37cf`](https://github.com/gioelemo/EngiAI/commit/63e37cf4075e26d43274c3f7c716a8baacb7289d))

- Test
  ([`d87b972`](https://github.com/gioelemo/EngiAI/commit/d87b972017f0b90b071708de5bebb5402b0b92cb))

- Test
  ([`fd5d692`](https://github.com/gioelemo/EngiAI/commit/fd5d692439bc03cbf9da85e2ab722d43b2791f4b))

- Three audit follow-ups — strict markers, prusa port, registry-backed --problem
  ([#372](https://github.com/gioelemo/EngiAI/pull/372),
  [`407b4f2`](https://github.com/gioelemo/EngiAI/commit/407b4f243cf9369e3f26d98d55dad63dd6b67b4e))

- Try to fix CI
  ([`2c27526`](https://github.com/gioelemo/EngiAI/commit/2c27526c4100a1011b21440e5ce2c4581b66b0b2))

- Update index
  ([`85b8a75`](https://github.com/gioelemo/EngiAI/commit/85b8a75b10a0c9dddc06198f2b442c546010745e))

- Update index
  ([`16aebdb`](https://github.com/gioelemo/EngiAI/commit/16aebdbe7d2df98600914b0ddec7f64be35ebd5c))

- Update index
  ([`441f32e`](https://github.com/gioelemo/EngiAI/commit/441f32e8ff3023444ee4c2fe78a6fb154d9e5571))

- Update index
  ([`5c0f051`](https://github.com/gioelemo/EngiAI/commit/5c0f051469910f4be8e534b70db12e8218106edb))

- Update index
  ([`f34be7a`](https://github.com/gioelemo/EngiAI/commit/f34be7aedb3ad3b35c651d7ca737ab01312cf681))

- Update index
  ([`ca1bac7`](https://github.com/gioelemo/EngiAI/commit/ca1bac79e095443f080aa3a1f67f7dcd97944126))

- Update instructions for demo
  ([`1149def`](https://github.com/gioelemo/EngiAI/commit/1149def1d100c344e26b3a027bea20a68b314e4c))

- Update paper index
  ([`cde1431`](https://github.com/gioelemo/EngiAI/commit/cde14319f16ed78e34a776bbcd931951cc25cd00))

- Update readme
  ([`7b119fe`](https://github.com/gioelemo/EngiAI/commit/7b119feefaa559405f769112edf55708c2dad06d))

- Update submodule index
  ([`df99d8c`](https://github.com/gioelemo/EngiAI/commit/df99d8ccae72318224fb99e24c0351a90338454e))

- Use google model for demo
  ([`5c14253`](https://github.com/gioelemo/EngiAI/commit/5c1425363f27b6f5998ee9a3dd76b5aca2cd49c3))

- Use google models for demo
  ([`30f2872`](https://github.com/gioelemo/EngiAI/commit/30f2872df776ec384b91b2549dac473f3cee55d3))

- Walk brace depth when truncating bib authors
  ([`3e42de1`](https://github.com/gioelemo/EngiAI/commit/3e42de122060db3978964f8dda09f3e14e01c8f7))

- **agents**: Address local reply recovery review blockers
  ([#437](https://github.com/gioelemo/EngiAI/pull/437),
  [`8c62132`](https://github.com/gioelemo/EngiAI/commit/8c62132b36cb0eed412d8cc0eef29e853f832123))

- **agents**: Address PR #279 review — finalize-call exemption, inner-salvage tests, nits
  ([#279](https://github.com/gioelemo/EngiAI/pull/279),
  [`964f17f`](https://github.com/gioelemo/EngiAI/commit/964f17f63a785f8a0bd6b7276331ffac421989a5))

- **agents**: Answer the tool calls a forced stop abandons
  ([#385](https://github.com/gioelemo/EngiAI/pull/385),
  [`0b1458d`](https://github.com/gioelemo/EngiAI/commit/0b1458dfc78031fb3ea58b143d4e6322e1b65f92))

- **agents**: Close the three follow-ups from the base-agent move
  ([#385](https://github.com/gioelemo/EngiAI/pull/385),
  [`0b1458d`](https://github.com/gioelemo/EngiAI/commit/0b1458dfc78031fb3ea58b143d4e6322e1b65f92))

- **agents**: Recover from web fetch alias calls
  ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **agents**: Recover suggestions-only local model replies
  ([#437](https://github.com/gioelemo/EngiAI/pull/437),
  [`8c62132`](https://github.com/gioelemo/EngiAI/commit/8c62132b36cb0eed412d8cc0eef29e853f832123))

- **agents**: Report unavailable printer control instead of nothing
  ([#385](https://github.com/gioelemo/EngiAI/pull/385),
  [`0b1458d`](https://github.com/gioelemo/EngiAI/commit/0b1458dfc78031fb3ea58b143d4e6322e1b65f92))

- **agents**: Stop a forced stop reading as a productive delegation
  ([#385](https://github.com/gioelemo/EngiAI/pull/385),
  [`0b1458d`](https://github.com/gioelemo/EngiAI/commit/0b1458dfc78031fb3ea58b143d4e6322e1b65f92))

- **agents**: Strip disabled capabilities from both prompts
  ([#381](https://github.com/gioelemo/EngiAI/pull/381),
  [`b25fdd6`](https://github.com/gioelemo/EngiAI/commit/b25fdd67340d54afffb557f5a26b09a5e099301f))

- **arxiv**: Ruff
  ([`82fa98e`](https://github.com/gioelemo/EngiAI/commit/82fa98e2aede88090a4f686b88c6066f4a8083e5))

- **arxiv**: Stream PDF download in chunks with a read timeout
  ([#249](https://github.com/gioelemo/EngiAI/pull/249),
  [`d1ce4a8`](https://github.com/gioelemo/EngiAI/commit/d1ce4a8acbda5f803b15eaa6a7ce76b128b24b4d))

- **baselines**: Evaluate baselines through evaluate_model
  ([`14e6ac0`](https://github.com/gioelemo/EngiAI/commit/14e6ac0ba0e0e0d27421b7241c8fc964d5bb3442))

- **baselines**: Let retrain jobs be submitted from the repo root
  ([`ca78d3f`](https://github.com/gioelemo/EngiAI/commit/ca78d3fb8f4b88655d031a2326bf0698f8ee68f5))

- **baselines**: Resolve the repo from the submit dir under sbatch
  ([`fbfea35`](https://github.com/gioelemo/EngiAI/commit/fbfea35dea9b25c4b1f5f6771b74a49bbd302f0f))

- **baselines**: Retrain from the reference template, not engiopt's script
  ([`3a79dd9`](https://github.com/gioelemo/EngiAI/commit/3a79dd9648e46f60a381d25c5b2272ba162d7a78))

- **benchmarks**: Add optimal_tool_calls to training_code prompts (copilot)
  ([#208](https://github.com/gioelemo/EngiAI/pull/208),
  [`880b884`](https://github.com/gioelemo/EngiAI/commit/880b8840821dfd457c20a3b77b8acda2bf5fdc42))

- **benchmarks**: Address novelty review — autojunk=False, encoding-safe read, docs
  ([#294](https://github.com/gioelemo/EngiAI/pull/294),
  [`d853924`](https://github.com/gioelemo/EngiAI/commit/d853924ec99df5a82e67974593850525fa6942ab))

- **benchmarks**: Address pr review — behavioural strictness guards, dataset-aware choices
  ([#372](https://github.com/gioelemo/EngiAI/pull/372),
  [`407b4f2`](https://github.com/gioelemo/EngiAI/commit/407b4f243cf9369e3f26d98d55dad63dd6b67b4e))

- **benchmarks**: Address t6 v2 pr2 ci (codespell, pyright, mypy on tests)
  ([#302](https://github.com/gioelemo/EngiAI/pull/302),
  [`169c766`](https://github.com/gioelemo/EngiAI/commit/169c7662baa9c35599cd9298043f9e55e15eb1ce))

- **benchmarks**: Address t6 v2 pr3 review (positional-only guard + stale comment)
  ([#303](https://github.com/gioelemo/EngiAI/pull/303),
  [`a122c98`](https://github.com/gioelemo/EngiAI/commit/a122c98a632e62811689889dfcc80ee8ce0a479e))

- **benchmarks**: Align compute_hpc_metrics with per-algorithm training_code layout
  ([#267](https://github.com/gioelemo/EngiAI/pull/267),
  [`64ad8e4`](https://github.com/gioelemo/EngiAI/commit/64ad8e40a641165bce85dad0326bf43847565323))

- **benchmarks**: Align the preflight's cell resolution with the scorer's
  ([#394](https://github.com/gioelemo/EngiAI/pull/394),
  [`410216e`](https://github.com/gioelemo/EngiAI/commit/410216edf763e96edc9200410d6bce657a1486ea))

- **benchmarks**: Allow training_code tier styles in extract_data --prompt-style
  ([#267](https://github.com/gioelemo/EngiAI/pull/267),
  [`64ad8e4`](https://github.com/gioelemo/EngiAI/commit/64ad8e40a641165bce85dad0326bf43847565323))

- **benchmarks**: Anti-cheat review — isolate probe RNG, tighten docs, dedup integrity read
  ([#286](https://github.com/gioelemo/EngiAI/pull/286),
  [`8ef2434`](https://github.com/gioelemo/EngiAI/commit/8ef24345a0a0d6520840c6b6897deaa7c276987d))

- **benchmarks**: Auto-resolve a bare Weave project name in extract_data
  ([#300](https://github.com/gioelemo/EngiAI/pull/300),
  [`35c4471`](https://github.com/gioelemo/EngiAI/commit/35c447101e7d69f4d504e7b879aa3e2893cf3603))

- **benchmarks**: Clearer error when ALGORITHM_MANIFEST is missing cgan_cnn_2d
  ([#226](https://github.com/gioelemo/EngiAI/pull/226),
  [`2fb600c`](https://github.com/gioelemo/EngiAI/commit/2fb600cf47872c56579059d984be95e66388deb2))

- **benchmarks**: Close two training-code scorer integrity holes
  ([#263](https://github.com/gioelemo/EngiAI/pull/263),
  [`a39e6bb`](https://github.com/gioelemo/EngiAI/commit/a39e6bb80f555be7d52e059baadffce4e952eb48))

- **benchmarks**: Constrain every --problem cli to the problem registry
  ([#372](https://github.com/gioelemo/EngiAI/pull/372),
  [`407b4f2`](https://github.com/gioelemo/EngiAI/commit/407b4f243cf9369e3f26d98d55dad63dd6b67b4e))

- **benchmarks**: Derive validate algorithm from stem + CLI --seed/--samples parity
  ([#265](https://github.com/gioelemo/EngiAI/pull/265),
  [`1bfdc64`](https://github.com/gioelemo/EngiAI/commit/1bfdc6459d54c650607c147505b57dfd3e7d84fc))

- **benchmarks**: Describe the actual blank marker, not phantom region markers, in the docstring
  ([#311](https://github.com/gioelemo/EngiAI/pull/311),
  [`c074aca`](https://github.com/gioelemo/EngiAI/commit/c074aca934d8b95b9f8ab4306b4545991f754264))

- **benchmarks**: Drop bogus wandb project-match preflight check (project is pinned to engiopt)
  ([#266](https://github.com/gioelemo/EngiAI/pull/266),
  [`107dde4`](https://github.com/gioelemo/EngiAI/commit/107dde4ab2344912a86ee473068cc31f682738d8))

- **benchmarks**: Drop dead backtick branch from _ARTIFACT_RE
  ([#225](https://github.com/gioelemo/EngiAI/pull/225),
  [`8ba8c6a`](https://github.com/gioelemo/EngiAI/commit/8ba8c6aa11a248b17c7c5fb91e1da036d437fd33))

- **benchmarks**: Drop the non-fetchable reference-algorithms cue from prompts
  ([#264](https://github.com/gioelemo/EngiAI/pull/264),
  [`a28583c`](https://github.com/gioelemo/EngiAI/commit/a28583c9f144024e1ea294137501f4b809f0117b))

- **benchmarks**: Expose t4-func/t5-func prompt styles in evaluate_agent CLI choices
  ([#285](https://github.com/gioelemo/EngiAI/pull/285),
  [`0ec1b2a`](https://github.com/gioelemo/EngiAI/commit/0ec1b2a820481eff254de640c3a86235d5300a49))

- **benchmarks**: Fail closed when model_quality cannot be graded
  ([#394](https://github.com/gioelemo/EngiAI/pull/394),
  [`410216e`](https://github.com/gioelemo/EngiAI/commit/410216edf763e96edc9200410d6bce657a1486ea))

- **benchmarks**: Functional-eval review fixes (seed, eval_mode guard, tensor sampler)
  ([#282](https://github.com/gioelemo/EngiAI/pull/282),
  [`3c3f775`](https://github.com/gioelemo/EngiAI/commit/3c3f775024fc3623db8b0a5b19ff6aac244b2ab4))

- **benchmarks**: Gate diffusion template wandb.finish on args.track
  ([#259](https://github.com/gioelemo/EngiAI/pull/259),
  [`70c9a8e`](https://github.com/gioelemo/EngiAI/commit/70c9a8e92a530a011a96ddb4b2dff79b82c06b79))

- **benchmarks**: Guard prompt-gen cli against undefined tiers + single-source algo default
  ([#319](https://github.com/gioelemo/EngiAI/pull/319),
  [`a589210`](https://github.com/gioelemo/EngiAI/commit/a5892109966c837d74666e32df5f53a920e46337))

- **benchmarks**: Guard prompt-gen cli against undefined tiers; single-source algo default
  ([#319](https://github.com/gioelemo/EngiAI/pull/319),
  [`a589210`](https://github.com/gioelemo/EngiAI/commit/a5892109966c837d74666e32df5f53a920e46337))

- **benchmarks**: Harden sacct retry + document unverified-state default in monitor
  ([#255](https://github.com/gioelemo/EngiAI/pull/255),
  [`6f77557`](https://github.com/gioelemo/EngiAI/commit/6f775573b52138724ebf1fd49cf910c1e1853b28))

- **benchmarks**: Honest training-job outcomes + failure logging + local-only dryrun
  ([#255](https://github.com/gioelemo/EngiAI/pull/255),
  [`6f77557`](https://github.com/gioelemo/EngiAI/commit/6f775573b52138724ebf1fd49cf910c1e1853b28))

- **benchmarks**: Keep per-run working-dir/SLURM-file isolation under canonical --algo
  ([#261](https://github.com/gioelemo/EngiAI/pull/261),
  [`eb5a3c5`](https://github.com/gioelemo/EngiAI/commit/eb5a3c53c81663c959d184279d627b4ab472bdbe))

- **benchmarks**: Key model_quality baseline off conditions, not the clobbered seed
  ([#313](https://github.com/gioelemo/EngiAI/pull/313),
  [`fec4404`](https://github.com/gioelemo/EngiAI/commit/fec4404b537824b87256b1ffbd156440f28c0979))

- **benchmarks**: Label the hpc-train-diff prompt style
  ([#407](https://github.com/gioelemo/EngiAI/pull/407),
  [`7e9e8c9`](https://github.com/gioelemo/EngiAI/commit/7e9e8c96b8c80dc6667a17351a9a9bc8d8d40610))

- **benchmarks**: Make an ungradable model_quality unscorable, not perfect
  ([#394](https://github.com/gioelemo/EngiAI/pull/394),
  [`410216e`](https://github.com/gioelemo/EngiAI/commit/410216edf763e96edc9200410d6bce657a1486ea))

- **benchmarks**: Narrow diffusion dispatch so diffusion_1d doesn't pick up the diffusers handler
  ([#231](https://github.com/gioelemo/EngiAI/pull/231),
  [`b6c7349`](https://github.com/gioelemo/EngiAI/commit/b6c7349d9ec5979c09be3fa9cc3e5077bb54fa72))

- **benchmarks**: Reject non-2D problems in VqganHandler.forward with a clear ValueError
  ([#232](https://github.com/gioelemo/EngiAI/pull/232),
  [`58ae2fd`](https://github.com/gioelemo/EngiAI/commit/58ae2fdfb1240c24df0080979ef83d1229612e31))

- **benchmarks**: Reject placeholder/ellipsis-stub writes in write_training_script
  ([#258](https://github.com/gioelemo/EngiAI/pull/258),
  [`7076328`](https://github.com/gioelemo/EngiAI/commit/70763280c33be8c2de28063125761b09088b187a))

- **benchmarks**: Repair the default prompt_file_template (s4)
  ([#371](https://github.com/gioelemo/EngiAI/pull/371),
  [`562850e`](https://github.com/gioelemo/EngiAI/commit/562850e0662a8124cf3a11e4652dd4af7c7e5c72))

- **benchmarks**: Require the evaluate_model tool in the training-code prompt
  ([#257](https://github.com/gioelemo/EngiAI/pull/257),
  [`ceb468e`](https://github.com/gioelemo/EngiAI/commit/ceb468e538c3fa95971b6a63df0dd6c243ace0b2))

- **benchmarks**: Resolve mypy + pyright errors on results-integrity changes
  ([#266](https://github.com/gioelemo/EngiAI/pull/266),
  [`107dde4`](https://github.com/gioelemo/EngiAI/commit/107dde4ab2344912a86ee473068cc31f682738d8))

- **benchmarks**: Score code_quality from an explicit static-check allowlist
  ([#256](https://github.com/gioelemo/EngiAI/pull/256),
  [`fb270dc`](https://github.com/gioelemo/EngiAI/commit/fb270dcfb8950cf6c1af546e01b62ef96e7318cf))

- **benchmarks**: Skip tagged-source contract test when engibench unimportable
  ([#211](https://github.com/gioelemo/EngiAI/pull/211),
  [`5a044b5`](https://github.com/gioelemo/EngiAI/commit/5a044b55a43bded57dbd9b6ba6c82a4d4893f143))

- **benchmarks**: Stop an unlabelled tier killing a whole stats table
  ([#407](https://github.com/gioelemo/EngiAI/pull/407),
  [`7e9e8c9`](https://github.com/gioelemo/EngiAI/commit/7e9e8c96b8c80dc6667a17351a9a9bc8d8d40610))

- **benchmarks**: Stop combined_overall_score turning an unscorable trial into 0.0
  ([#394](https://github.com/gioelemo/EngiAI/pull/394),
  [`410216e`](https://github.com/gioelemo/EngiAI/commit/410216edf763e96edc9200410d6bce657a1486ea))

- **benchmarks**: T6 harness review — module-scope Generator/sample, wandb.finish, seeding
  ([#295](https://github.com/gioelemo/EngiAI/pull/295),
  [`a0b3749`](https://github.com/gioelemo/EngiAI/commit/a0b37491d95878ecc03b923563be4ece0b063b2d))

- **benchmarks**: T6 review — require latent_dim in wandb config + single-Generator checkpoint
  ([#293](https://github.com/gioelemo/EngiAI/pull/293),
  [`e111105`](https://github.com/gioelemo/EngiAI/commit/e111105c764f6af6d51e01719abd076bf64064aa))

- **benchmarks**: T6 — log designs under a fixed key so wandb shows one slider panel
  ([#297](https://github.com/gioelemo/EngiAI/pull/297),
  [`978485d`](https://github.com/gioelemo/EngiAI/commit/978485de8f2c044c6354abb533b47dd46edb44d8))

- **benchmarks**: T6 — match engiopt run-name (bare seed, drop the "seed" prefix)
  ([#297](https://github.com/gioelemo/EngiAI/pull/297),
  [`978485d`](https://github.com/gioelemo/EngiAI/commit/978485de8f2c044c6354abb533b47dd46edb44d8))

- **benchmarks**: T6 — skip design-grid logging in the offline dryrun
  ([#297](https://github.com/gioelemo/EngiAI/pull/297),
  [`978485d`](https://github.com/gioelemo/EngiAI/commit/978485de8f2c044c6354abb533b47dd46edb44d8))

- **benchmarks**: Train+score the canonical wandb artifact (model_quality integrity)
  ([#261](https://github.com/gioelemo/EngiAI/pull/261),
  [`eb5a3c5`](https://github.com/gioelemo/EngiAI/commit/eb5a3c53c81663c959d184279d627b4ab472bdbe))

- **benchmarks**: Training-code audit fixes — validate algo derivation, CLI parity, doc refresh
  ([#265](https://github.com/gioelemo/EngiAI/pull/265),
  [`1bfdc64`](https://github.com/gioelemo/EngiAI/commit/1bfdc6459d54c650607c147505b57dfd3e7d84fc))

- **benchmarks**: Training-code prompt cleanup (reference cue, registry naming, docstring)
  ([#264](https://github.com/gioelemo/EngiAI/pull/264),
  [`a28583c`](https://github.com/gioelemo/EngiAI/commit/a28583c9f144024e1ea294137501f4b809f0117b))

- **benchmarks**: Training-code scorer -- don't credit skipped dryruns; decouple code_quality
  ([#256](https://github.com/gioelemo/EngiAI/pull/256),
  [`fb270dc`](https://github.com/gioelemo/EngiAI/commit/fb270dcfb8950cf6c1af546e01b62ef96e7318cf))

- **benchmarks**: Training-code scorer — don't credit skipped dryruns; decouple code_quality
  ([#256](https://github.com/gioelemo/EngiAI/pull/256),
  [`fb270dc`](https://github.com/gioelemo/EngiAI/commit/fb270dcfb8950cf6c1af546e01b62ef96e7318cf))

- **benchmarks**: Training_code grid results-integrity (extract, seed, preflight, manifest)
  ([#266](https://github.com/gioelemo/EngiAI/pull/266),
  [`107dde4`](https://github.com/gioelemo/EngiAI/commit/107dde4ab2344912a86ee473068cc31f682738d8))

- **benchmarks**: Uniform optimal workflow + clarify T5 region map (copilot)
  ([#208](https://github.com/gioelemo/EngiAI/pull/208),
  [`880b884`](https://github.com/gioelemo/EngiAI/commit/880b8840821dfd457c20a3b77b8acda2bf5fdc42))

- **benchmarks**: Wire --algorithm CLI flag to match the module docstring
  ([#229](https://github.com/gioelemo/EngiAI/pull/229),
  [`8967de1`](https://github.com/gioelemo/EngiAI/commit/8967de14c3cf7d4b73a6fe807bfd8b239b2974ad))

- **benchmarks**: Wire func styles + EVAL_RESULTS_BASE_DIR into the analysis CLIs
  ([#287](https://github.com/gioelemo/EngiAI/pull/287),
  [`fa8e22f`](https://github.com/gioelemo/EngiAI/commit/fa8e22f75c82820a530225fea632d066f4ab339a))

- **benchmarks**: Write the run manifest before launching the evaluation
  ([#266](https://github.com/gioelemo/EngiAI/pull/266),
  [`107dde4`](https://github.com/gioelemo/EngiAI/commit/107dde4ab2344912a86ee473068cc31f682738d8))

- **build**: Compose the all extra so the docs theme cannot drift
  ([#370](https://github.com/gioelemo/EngiAI/pull/370),
  [`ffe8f51`](https://github.com/gioelemo/EngiAI/commit/ffe8f51cf4731eea9fba22d711361bac60c7ad16))

- **build**: Install the test extra so make install && make test works
  ([#370](https://github.com/gioelemo/EngiAI/pull/370),
  [`ffe8f51`](https://github.com/gioelemo/EngiAI/commit/ffe8f51cf4731eea9fba22d711361bac60c7ad16))

- **cgan**: Configurable generator output activation (new
  ([#242](https://github.com/gioelemo/EngiAI/pull/242),
  [`735c3d8`](https://github.com/gioelemo/EngiAI/commit/735c3d8437106798de36284d710273b3855a75dc))

- **ci**: Check out submodules in mypy lint job
  ([`f19fa59`](https://github.com/gioelemo/EngiAI/commit/f19fa592afc3817676c7a2fc44ea33afcddd9fdc))

- **ci**: Revert submodule checkout, suppress mypy attr-defined
  ([`083df3f`](https://github.com/gioelemo/EngiAI/commit/083df3f020ae7a315207bdea7f1f26f4a36e4f12))

- **ci**: Type-check against the langchain-core the app ships
  ([`81fbee8`](https://github.com/gioelemo/EngiAI/commit/81fbee8b84b102fd6d4bcf4638bb498387cd9aba))

- **cleanup**: Address review — doc drift, a stronger grid guard, guard tests
  ([#370](https://github.com/gioelemo/EngiAI/pull/370),
  [`ffe8f51`](https://github.com/gioelemo/EngiAI/commit/ffe8f51cf4731eea9fba22d711361bac60c7ad16))

- **contract-validator**: Anchor "generator" key check to torch.save call (copilot)
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **contract-validator**: Ast-walk for "generator" key (copilot review)
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **contract-validator**: Ast-walk for wandb.artifact + log_artifact calls (copilot)
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **contract-validator**: Default latent_dim to 32, matching engiopt (copilot review)
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **contract-validator**: Explicitly set __file__ on dynamic module
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **contract-validator**: Narrow node type in _has_linked_seed_alias for mypy
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **contract-validator**: Per-field names on import-error path (copilot)
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **contract-validator**: Require wandb receiver on artifact calls (copilot)
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **contract-validator**: Tie seed alias to generator artifact specifically (copilot)
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **contract-validator**: Use compile+exec instead of importlib loader
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **contract-validator**: Work around engibench list_problems() __file__ bug
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **demo**: Handle Tavily 401/403 and placeholder keys gracefully
  ([`cffed87`](https://github.com/gioelemo/EngiAI/commit/cffed8721970219c3d611b6207e331d95b2e6aa7))

- **demo**: Improve rendering when no extension is provided
  ([`dfcd85b`](https://github.com/gioelemo/EngiAI/commit/dfcd85b9d5379ef480a335e6e22a883747e42212))

- **demo**: Re-declare the cuda wheel index arg after from
  ([#189](https://github.com/gioelemo/EngiAI/pull/189),
  [`cca2ad9`](https://github.com/gioelemo/EngiAI/commit/cca2ad9b4e75aa6d2eea70e53c53378a65261f19))

- **demo**: Tolerate missing Tavily config
  ([`649655a`](https://github.com/gioelemo/EngiAI/commit/649655a1502ffbedbca610ed8b1a01fedd6a303b))

- **deployment**: Address review feedback ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **deps**: Bump engibench to dbd753b4 for the photonics per-call wavelength fix
  ([`d730370`](https://github.com/gioelemo/EngiAI/commit/d73037021960a496e4a8b00f0dfede89ca5837f9))

- **deps**: Pin mcp below 2.0 for the chatbot too
  ([#351](https://github.com/gioelemo/EngiAI/pull/351),
  [`9fadfa4`](https://github.com/gioelemo/EngiAI/commit/9fadfa4f6748d98ceefe9150cb63452fe3b7638b))

- **deps**: Pin mcp below 2.0 in both the server and the chatbot
  ([#351](https://github.com/gioelemo/EngiAI/pull/351),
  [`9fadfa4`](https://github.com/gioelemo/EngiAI/commit/9fadfa4f6748d98ceefe9150cb63452fe3b7638b))

- **diagrams**: Correct the deployment and architecture diagrams
  ([#400](https://github.com/gioelemo/EngiAI/pull/400),
  [`c0cd5ca`](https://github.com/gioelemo/EngiAI/commit/c0cd5ca1a0115081707f84b8ba29820d4a0b40af))

- **docker**: Let compose create the postgres volume on a fresh clone
  ([#370](https://github.com/gioelemo/EngiAI/pull/370),
  [`ffe8f51`](https://github.com/gioelemo/EngiAI/commit/ffe8f51cf4731eea9fba22d711361bac60c7ad16))

- **docker**: Route Ollama requests to host ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **docs**: Build on Vercel through uv, and say so when it fails
  ([`339a2b5`](https://github.com/gioelemo/EngiAI/commit/339a2b5447f96e997cc55ded9ad2ad7354b70d98))

- **docs**: Build the API reference without the ML stack
  ([`5dfb853`](https://github.com/gioelemo/EngiAI/commit/5dfb8536fbd2315ba56244150a5f66a4bb23df00))

- **docs**: Install into a virtualenv on Vercel
  ([`0867b77`](https://github.com/gioelemo/EngiAI/commit/0867b77607410773b68f547d0f003411a8d578dc))

- **docs**: Pin the locale, and keep the doctree cache unpublished
  ([`286969e`](https://github.com/gioelemo/EngiAI/commit/286969eac1a40886357e0cfe55762b2d0436d299))

- **e2e**: Track the settings defaults #425 changed
  ([`0f55c7d`](https://github.com/gioelemo/EngiAI/commit/0f55c7dbf5a83e6e6994a12d1f663c324b661d9e))

- **e2e**: Wait for script idle instead of networkidle
  ([`8268ec2`](https://github.com/gioelemo/EngiAI/commit/8268ec2a5f8b7db001eab13d9a180cd40497ef8c))

- **e2e**: Wait for the first script run in the live_page fixture
  ([`3630bf9`](https://github.com/gioelemo/EngiAI/commit/3630bf9d3eb1c4bf4c81d24ffe4bb097eab9af6b))

- **engibench**: Guard checkpoint n_conds and retire v0 baselines
  ([#406](https://github.com/gioelemo/EngiAI/pull/406),
  [`7ed44fa`](https://github.com/gioelemo/EngiAI/commit/7ed44fa96ae3056f267582af0bb69dbb4eebd01a))

- **engiopt**: Drive the canonical eval through `python -m engiopt.evaluate`
  ([`e6157d4`](https://github.com/gioelemo/EngiAI/commit/e6157d4741841afce7d0d65a4626f82fccf5b978))

- **engiopt**: Resolve text-null checkpoints from local cache
  ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **eval**: Clean up staged checkpoints and report what the eval ran
  ([`2b96c09`](https://github.com/gioelemo/EngiAI/commit/2b96c09bc9f84a37fae61b43ab3cf7ac09e554a6))

- **eval**: Draw the canonical test set with the model's seed
  ([`64ca9b5`](https://github.com/gioelemo/EngiAI/commit/64ca9b53fe7314c77bbd127c321689cd13c29859))

- **eval**: Score hpc_train_photonics2d mmd-only
  ([`65fab33`](https://github.com/gioelemo/EngiAI/commit/65fab334ad318731814644ce68f11c12d495e1a1))

- **evaluate_agent**: Allow training_code_beams2d prompt styles in --prompt-style
  ([#222](https://github.com/gioelemo/EngiAI/pull/222),
  [`ac88090`](https://github.com/gioelemo/EngiAI/commit/ac880902db894acb163ce6a48bef610fc6231164))

- **figures**: Enlarge figure text and correct the deployment diagrams
  ([#400](https://github.com/gioelemo/EngiAI/pull/400),
  [`c0cd5ca`](https://github.com/gioelemo/EngiAI/commit/c0cd5ca1a0115081707f84b8ba29820d4a0b40af))

- **functional-eval**: Score through engiopt's metric registry, not the removed aggregate
  ([`1ae3a3f`](https://github.com/gioelemo/EngiAI/commit/1ae3a3fb6bf5a5cb1c36132f11c3958f1cc65b58))

- **hpc**: Require summaries after tool results
  ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **index**: Update index
  ([`510b0bd`](https://github.com/gioelemo/EngiAI/commit/510b0bd8a9e90d4780061d378b8e8087d9f294a3))

- **index**: Update index
  ([`a5d994a`](https://github.com/gioelemo/EngiAI/commit/a5d994a3c7fdd8f37dbd166f9fe950b3b958f289))

- **index**: Update index
  ([`9e18aca`](https://github.com/gioelemo/EngiAI/commit/9e18aca30cfee8f83a1961ceffe296abcb4b99e6))

- **index**: Update thesis index
  ([`262949d`](https://github.com/gioelemo/EngiAI/commit/262949da6d458d938bd9dd4446645e144cecb9b7))

- **lint**: Exclude the vendored streamlit skill from ruff
  ([`bfb81c8`](https://github.com/gioelemo/EngiAI/commit/bfb81c8a7d965434c18d2025ca700cadc22e7306))

- **lint**: Let mypy ignore streamlit submodules
  ([`afa1690`](https://github.com/gioelemo/EngiAI/commit/afa1690a4f3e5df018e4361150998bfaa56e43cf))

- **lint**: Sort deferred wandb/weave imports for ci ruff
  ([`6d13c9e`](https://github.com/gioelemo/EngiAI/commit/6d13c9eb266e8f005073b9a672c0e6eb39de0bb5))

- **logging**: Name the script loggers, and take ownership of the harness config
  ([#365](https://github.com/gioelemo/EngiAI/pull/365),
  [`0326c25`](https://github.com/gioelemo/EngiAI/commit/0326c2504d7a54c06c5483509de03d393b9fce59))

- **macos-app**: Align the test bundle deployment target with the app
  ([#436](https://github.com/gioelemo/EngiAI/pull/436),
  [`eb16c75`](https://github.com/gioelemo/EngiAI/commit/eb16c75556c9304b58c927d15ade3bbb9fea6977))

- **macos-app**: Derive the default project folder from the launcher location
  ([#436](https://github.com/gioelemo/EngiAI/pull/436),
  [`eb16c75`](https://github.com/gioelemo/EngiAI/commit/eb16c75556c9304b58c927d15ade3bbb9fea6977))

- **macos-app**: Let Compose resolve its own files so COMPOSE_FILE is honoured
  ([#436](https://github.com/gioelemo/EngiAI/pull/436),
  [`eb16c75`](https://github.com/gioelemo/EngiAI/commit/eb16c75556c9304b58c927d15ade3bbb9fea6977))

- **macos-app**: Tighten HPC username handling and unexpected-drop reporting
  ([#436](https://github.com/gioelemo/EngiAI/pull/436),
  [`eb16c75`](https://github.com/gioelemo/EngiAI/commit/eb16c75556c9304b58c927d15ade3bbb9fea6977))

- **make**: Route docker-restart through the wrapper, gate formatting, complete .PHONY
  ([#370](https://github.com/gioelemo/EngiAI/pull/370),
  [`ffe8f51`](https://github.com/gioelemo/EngiAI/commit/ffe8f51cf4731eea9fba22d711361bac60c7ad16))

- **mcp**: Do not crash on json schema union types
  ([#377](https://github.com/gioelemo/EngiAI/pull/377),
  [`7f06c34`](https://github.com/gioelemo/EngiAI/commit/7f06c34887d0983410a11ead93286a2b22ac8ba2))

- **mcp**: Namespace the allowed-hosts env per server
  ([#378](https://github.com/gioelemo/EngiAI/pull/378),
  [`dfa6565`](https://github.com/gioelemo/EngiAI/commit/dfa6565c2c0c86b019f1fd54e7cf94c45db6822c))

- **mcp**: Treat a blank allowlist override as unset
  ([#378](https://github.com/gioelemo/EngiAI/pull/378),
  [`dfa6565`](https://github.com/gioelemo/EngiAI/commit/dfa6565c2c0c86b019f1fd54e7cf94c45db6822c))

- **mmore**: Derive a patched image so live-retrieval actually runs
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **mmore**: Floor the job-poll backoff so it cannot busy-spin
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **mmore**: Install a system ca bundle in the derived image
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **mmore**: Keep the gpu path alive through make, and guard the four-way pin
  ([#390](https://github.com/gioelemo/EngiAI/pull/390),
  [`3a373cb`](https://github.com/gioelemo/EngiAI/commit/3a373cb2a7c692395c20168a8589e19cb93d3e71))

- **mmore**: Make the documented knobs real and harden the ingest paths
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **mmore**: Rebuild the derived image instead of pulling it
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **mmore**: Reword a comment codespell reads as a typo
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **mmore**: Route the eval compose targets through the wrapper
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **mmore**: Stop pre-commit corrupting the frozen v1 patches
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **ollama**: Configure generation limits at initialization
  ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **ollama**: Recover empty routing decisions ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **ollama**: Retry empty final responses ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **pdf-export**: Force trimesh.load_mesh to return Trimesh, not Scene
  ([#204](https://github.com/gioelemo/EngiAI/pull/204),
  [`46b7355`](https://github.com/gioelemo/EngiAI/commit/46b73556bddfe7d85af76d1cf7237df8849b290d))

- **photonics**: Keep SEEDS at the 5-seed default for beams2d parity
  ([`4c4d696`](https://github.com/gioelemo/EngiAI/commit/4c4d696cf9942fa54653288982f75383505f948c))

- **photonics2d**: Condition on the 3 keys the dataset has, not the 6 declared
  ([`a9cdd1b`](https://github.com/gioelemo/EngiAI/commit/a9cdd1bd6f3eeff1f7833911ec5d99eff447d65d))

- **plots**: Darken tier-figure given-block labels
  ([#318](https://github.com/gioelemo/EngiAI/pull/318),
  [`7549c0b`](https://github.com/gioelemo/EngiAI/commit/7549c0b73e9f1ca60878d898d7ba112889c46ebc))

- **plots**: Declare problem choices from the registry
  ([#387](https://github.com/gioelemo/EngiAI/pull/387),
  [`9732beb`](https://github.com/gioelemo/EngiAI/commit/9732beb14711b1997b5d34daf2d6fd82de7bde01))

- **plots**: Drop tier-figure arrow, widen boxes to fit labels
  ([#318](https://github.com/gioelemo/EngiAI/pull/318),
  [`7549c0b`](https://github.com/gioelemo/EngiAI/commit/7549c0b73e9f1ca60878d898d7ba112889c46ebc))

- **plots**: Emit a short caption for the training-code table
  ([#332](https://github.com/gioelemo/EngiAI/pull/332),
  [`8978df5`](https://github.com/gioelemo/EngiAI/commit/8978df59e484397070e460557f2b9ce3b83f4622))

- **plots**: Enlarge figure text to at least footnote size
  ([#400](https://github.com/gioelemo/EngiAI/pull/400),
  [`c0cd5ca`](https://github.com/gioelemo/EngiAI/commit/c0cd5ca1a0115081707f84b8ba29820d4a0b40af))

- **plots**: Guard the script that makes the paper's figures, via one shared check
  ([#394](https://github.com/gioelemo/EngiAI/pull/394),
  [`410216e`](https://github.com/gioelemo/EngiAI/commit/410216edf763e96edc9200410d6bce657a1486ea))

- **plots**: Label Gemini's coincident T4/T5 lines in the two-track figure
  ([#317](https://github.com/gioelemo/EngiAI/pull/317),
  [`adacc82`](https://github.com/gioelemo/EngiAI/commit/adacc82f495b309841b9af1d89a6c43bb6c4ab50))

- **plots**: Label scored-zero bars so they don't read as missing
  ([#317](https://github.com/gioelemo/EngiAI/pull/317),
  [`adacc82`](https://github.com/gioelemo/EngiAI/commit/adacc82f495b309841b9af1d89a6c43bb6c4ab50))

- **plots**: Make tc_two_track slopegraph compact, move legend out of the lines
  ([#333](https://github.com/gioelemo/EngiAI/pull/333),
  [`715c751`](https://github.com/gioelemo/EngiAI/commit/715c751a46c9e14c0b95b985ed6b5df39bf29d30))

- **plots**: More readable tier-explainer (contrast + larger fonts)
  ([#318](https://github.com/gioelemo/EngiAI/pull/318),
  [`7549c0b`](https://github.com/gioelemo/EngiAI/commit/7549c0b73e9f1ca60878d898d7ba112889c46ebc))

- **plots**: Refuse to average unscorable trials instead of dropping them
  ([#394](https://github.com/gioelemo/EngiAI/pull/394),
  [`410216e`](https://github.com/gioelemo/EngiAI/commit/410216edf763e96edc9200410d6bce657a1486ea))

- **plots**: Stop two generators writing the same paper figure names
  ([#370](https://github.com/gioelemo/EngiAI/pull/370),
  [`ffe8f51`](https://github.com/gioelemo/EngiAI/commit/ffe8f51cf4731eea9fba22d711361bac60c7ad16))

- **plots**: Two-track top row uses job_completed (exact x/5)
  ([#280](https://github.com/gioelemo/EngiAI/pull/280),
  [`5e4e2d3`](https://github.com/gioelemo/EngiAI/commit/5e4e2d307e62e6932cdb835c4ca4806ffeb2e585))

- **prompts**: Route slicing and printing to prusa_agent, not cli_agent
  ([#423](https://github.com/gioelemo/EngiAI/pull/423),
  [`81e2f53`](https://github.com/gioelemo/EngiAI/commit/81e2f53ba551cfcc065a700edd97e312dcd4d069))

- **prusa**: Bound the mcp major in the server image too
  ([#353](https://github.com/gioelemo/EngiAI/pull/353),
  [`042f5c9`](https://github.com/gioelemo/EngiAI/commit/042f5c9a5e6a70437a9a55653c64c36b02f41701))

- **prusa**: Bump the pinned prusa-mcp past the slicing tools
  ([#423](https://github.com/gioelemo/EngiAI/pull/423),
  [`81e2f53`](https://github.com/gioelemo/EngiAI/commit/81e2f53ba551cfcc065a700edd97e312dcd4d069))

- **prusa**: Export the bind vars so run.sh and the server agree on the port
  ([#372](https://github.com/gioelemo/EngiAI/pull/372),
  [`407b4f2`](https://github.com/gioelemo/EngiAI/commit/407b4f243cf9369e3f26d98d55dad63dd6b67b4e))

- **prusa**: Gate slice_stl when it names a destination, scope to the open chat
  ([#423](https://github.com/gioelemo/EngiAI/pull/423),
  [`81e2f53`](https://github.com/gioelemo/EngiAI/commit/81e2f53ba551cfcc065a700edd97e312dcd4d069))

- **prusa**: Keep OAuth login admin-only ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **prusa**: Make the image agree with itself about the port
  ([#353](https://github.com/gioelemo/EngiAI/pull/353),
  [`042f5c9`](https://github.com/gioelemo/EngiAI/commit/042f5c9a5e6a70437a9a55653c64c36b02f41701))

- **prusa**: Pin mcp below 2.0 so the server starts
  ([#351](https://github.com/gioelemo/EngiAI/pull/351),
  [`9fadfa4`](https://github.com/gioelemo/EngiAI/commit/9fadfa4f6748d98ceefe9150cb63452fe3b7638b))

- **prusa**: Render the confirmation card literally and restart expiry on approval
  ([#423](https://github.com/gioelemo/EngiAI/pull/423),
  [`81e2f53`](https://github.com/gioelemo/EngiAI/commit/81e2f53ba551cfcc065a700edd97e312dcd4d069))

- **prusa**: Scope approvals per session, gate unknown tools, dedupe requests
  ([#423](https://github.com/gioelemo/EngiAI/pull/423),
  [`81e2f53`](https://github.com/gioelemo/EngiAI/commit/81e2f53ba551cfcc065a700edd97e312dcd4d069))

- **prusa**: Show the print warning on the card, not just to the model
  ([#423](https://github.com/gioelemo/EngiAI/pull/423),
  [`81e2f53`](https://github.com/gioelemo/EngiAI/commit/81e2f53ba551cfcc065a700edd97e312dcd4d069))

- **prusa-mcp**: Stub mcp SDK boundary so server tests are hermetic and CI-stable
  ([#243](https://github.com/gioelemo/EngiAI/pull/243),
  [`05d9ab3`](https://github.com/gioelemo/EngiAI/commit/05d9ab3fa651ace5176ff5664af547aa55905f6d))

- **scorer**: Accept python -m engiopt.evaluate in the cli fallback
  ([`04d77da`](https://github.com/gioelemo/EngiAI/commit/04d77da985ec13b28eefce21522b1a77bbfe764b))

- **scorers**: Anchor training_code dryrun match to slurm_file basename
  ([#221](https://github.com/gioelemo/EngiAI/pull/221),
  [`97ed797`](https://github.com/gioelemo/EngiAI/commit/97ed79796d7150d5741542134297706cd7c6e72c))

- **scorers**: Correlate training_code job_completion to the full-run job_id
  ([#221](https://github.com/gioelemo/EngiAI/pull/221),
  [`97ed797`](https://github.com/gioelemo/EngiAI/commit/97ed79796d7150d5741542134297706cd7c6e72c))

- **scorers**: Make validate authoritative for training_code syntax dimension
  ([#221](https://github.com/gioelemo/EngiAI/pull/221),
  [`97ed797`](https://github.com/gioelemo/EngiAI/commit/97ed79796d7150d5741542134297706cd7c6e72c))

- **scorers**: Restrict training_code metric fallback to tool messages
  ([#221](https://github.com/gioelemo/EngiAI/pull/221),
  [`97ed797`](https://github.com/gioelemo/EngiAI/commit/97ed79796d7150d5741542134297706cd7c6e72c))

- **scorers**: Training_code job_completion no longer credits empty slurm_file
  ([#221](https://github.com/gioelemo/EngiAI/pull/221),
  [`97ed797`](https://github.com/gioelemo/EngiAI/commit/97ed79796d7150d5741542134297706cd7c6e72c))

- **scripts**: Actionable error when target dir exists but is invalid
  ([#213](https://github.com/gioelemo/EngiAI/pull/213),
  [`1b7a72e`](https://github.com/gioelemo/EngiAI/commit/1b7a72ec3564af5cb0f7f00fad6005c09d03ff85))

- **scripts**: Keep the cluster venv honest about the engibench pin
  ([`f83336a`](https://github.com/gioelemo/EngiAI/commit/f83336a3dc7499a5ac6ffe9a0f15d8027b528b74))

- **scripts**: Make extract-novel-designs executable and pyright-clean
  ([`81477c6`](https://github.com/gioelemo/EngiAI/commit/81477c636e2709647b2b7d2819168bf86ea683e4))

- **scripts**: Sync setup_engiopt_remote.sh pins with pyproject.toml
  ([#262](https://github.com/gioelemo/EngiAI/pull/262),
  [`6779e02`](https://github.com/gioelemo/EngiAI/commit/6779e02f2d763dd3dca8bcdfa2c546a74c9a1234))

- **scripts**: Use cuda/12.1.1 and tolerate module-load warnings
  ([#213](https://github.com/gioelemo/EngiAI/pull/213),
  [`1b7a72e`](https://github.com/gioelemo/EngiAI/commit/1b7a72ec3564af5cb0f7f00fad6005c09d03ff85))

- **search**: Make keyless web search resilient
  ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **search**: Use supported keyless fallback engines
  ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **services**: Stop canvas mutations from evicting live drawings
  ([#379](https://github.com/gioelemo/EngiAI/pull/379),
  [`bd656c9`](https://github.com/gioelemo/EngiAI/commit/bd656c959112391939731256c23b3c795cd39086))

- **stats**: Emit W-Derived label + bump paper submodule (jmd review pass)
  ([`2b3b377`](https://github.com/gioelemo/EngiAI/commit/2b3b3774c9ea4db4dbbbc00d6647e1ef48e8dd78))

- **stats**: Handle all-missing-composite cell without a degenerate bootstrap
  ([#330](https://github.com/gioelemo/EngiAI/pull/330),
  [`93b7644`](https://github.com/gioelemo/EngiAI/commit/93b7644be19f3920d491be9489c72165a1fcae91))

- **stats**: Pin scipy floor, correct summary labels, guard missing composite
  ([#330](https://github.com/gioelemo/EngiAI/pull/330),
  [`93b7644`](https://github.com/gioelemo/EngiAI/commit/93b7644be19f3920d491be9489c72165a1fcae91))

- **stats**: Report disjoint replicate pairing as no-data, not a tie
  ([#330](https://github.com/gioelemo/EngiAI/pull/330),
  [`93b7644`](https://github.com/gioelemo/EngiAI/commit/93b7644be19f3920d491be9489c72165a1fcae91))

- **stats**: Stop telling the reader a NaN composite means a broken field
  ([#394](https://github.com/gioelemo/EngiAI/pull/394),
  [`410216e`](https://github.com/gioelemo/EngiAI/commit/410216edf763e96edc9200410d6bce657a1486ea))

- **stl**: Align connectivity report with user-supplied threshold
  ([#204](https://github.com/gioelemo/EngiAI/pull/204),
  [`46b7355`](https://github.com/gioelemo/EngiAI/commit/46b73556bddfe7d85af76d1cf7237df8849b290d))

- **supervisor**: Pin structured output to function_calling
  ([`e8fe344`](https://github.com/gioelemo/EngiAI/commit/e8fe344a6dbf88b37b4247caa923302eea19bdc3))

- **sync**: Fix thesis sync script
  ([`699eef5`](https://github.com/gioelemo/EngiAI/commit/699eef51306967ec87aefe0cf7880e04b18d27ed))

- **sync**: Make a misconfigured paper sync fatal instead of a silent no-op
  ([#370](https://github.com/gioelemo/EngiAI/pull/370),
  [`ffe8f51`](https://github.com/gioelemo/EngiAI/commit/ffe8f51cf4731eea9fba22d711361bac60c7ad16))

- **sync**: Point the jmd paper prompt sync at the t6v2 tier
  ([#367](https://github.com/gioelemo/EngiAI/pull/367),
  [`d666b90`](https://github.com/gioelemo/EngiAI/commit/d666b9074394bfda825e80fd46d3378dcb677efa))

- **sync**: Point the paper sync targets at the live jmd config
  ([#370](https://github.com/gioelemo/EngiAI/pull/370),
  [`ffe8f51`](https://github.com/gioelemo/EngiAI/commit/ffe8f51cf4731eea9fba22d711361bac60c7ad16))

- **sync**: Wrong sync in paper
  ([`b5a7ac0`](https://github.com/gioelemo/EngiAI/commit/b5a7ac0634886d96a31b9e069ac9d4350b58b535))

- **test**: Pin the voice provider instead of trusting the default
  ([`1b2b496`](https://github.com/gioelemo/EngiAI/commit/1b2b496cf21697a3094f52894cb706910ac57973))

- **tests**: Isolate e2e state and retarget two streamlit-1.62 assertions
  ([#414](https://github.com/gioelemo/EngiAI/pull/414),
  [`636b951`](https://github.com/gioelemo/EngiAI/commit/636b951d1779e12f71481b1dc4dd6ce001b4722b))

- **tests**: Make marker and config strictness actually enforce
  ([#372](https://github.com/gioelemo/EngiAI/pull/372),
  [`407b4f2`](https://github.com/gioelemo/EngiAI/commit/407b4f243cf9369e3f26d98d55dad63dd6b67b4e))

- **tests**: Narrow importlib spec optional for pyright
  ([#324](https://github.com/gioelemo/EngiAI/pull/324),
  [`bf70998`](https://github.com/gioelemo/EngiAI/commit/bf7099818d8a614dd76d281fc4422053042700c3))

- **tests**: Narrow importlib spec optional for pyright
  ([#323](https://github.com/gioelemo/EngiAI/pull/323),
  [`8117ecf`](https://github.com/gioelemo/EngiAI/commit/8117ecf9d2e11870604f9801c499fa7b889f5268))

- **tests**: Narrow optionals for pyright in the mcp tool loader tests
  ([#377](https://github.com/gioelemo/EngiAI/pull/377),
  [`7f06c34`](https://github.com/gioelemo/EngiAI/commit/7f06c34887d0983410a11ead93286a2b22ac8ba2))

- **tests**: Rename a placeholder codespell reads as a typo
  ([#383](https://github.com/gioelemo/EngiAI/pull/383),
  [`5105e7c`](https://github.com/gioelemo/EngiAI/commit/5105e7c54b35bbe2a0be3ea65a34b6f1b27e1a0f))

- **tests**: Require pytest>=9 and correct four doc imprecisions
  ([#372](https://github.com/gioelemo/EngiAI/pull/372),
  [`407b4f2`](https://github.com/gioelemo/EngiAI/commit/407b4f243cf9369e3f26d98d55dad63dd6b67b4e))

- **tests**: Satisfy ARG001 in the mmore pin guard
  ([#390](https://github.com/gioelemo/EngiAI/pull/390),
  [`3a373cb`](https://github.com/gioelemo/EngiAI/commit/3a373cb2a7c692395c20168a8589e19cb93d3e71))

- **tests**: Stop the routing tests reaching for live mcp servers
  ([#381](https://github.com/gioelemo/EngiAI/pull/381),
  [`b25fdd6`](https://github.com/gioelemo/EngiAI/commit/b25fdd67340d54afffb557f5a26b09a5e099301f))

- **tools**: Clean up staged script after validate_slurm_script test-only
  ([#219](https://github.com/gioelemo/EngiAI/pull/219),
  [`b0ddf52`](https://github.com/gioelemo/EngiAI/commit/b0ddf520536c89666859544e8e6b16a9076207a7))

- **tools**: Constrain convert_design_to_stl problem_type to a Literal
  ([`a10a2a1`](https://github.com/gioelemo/EngiAI/commit/a10a2a13e7f5d3201bc7b6e8e75e4e99d93be8f1))

- **tools**: Drop redundant NotImplementedError wrapping in _check_family_and_forward
  ([#228](https://github.com/gioelemo/EngiAI/pull/228),
  [`946ea37`](https://github.com/gioelemo/EngiAI/commit/946ea3737b07267de1b2fd715a19843a438cb4fd))

- **tools**: Exclusive-create the versioned write to survive cross-process races
  ([#224](https://github.com/gioelemo/EngiAI/pull/224),
  [`19c2fca`](https://github.com/gioelemo/EngiAI/commit/19c2fca33fbd0735ae8fa624507b3e2a0dd4592f))

- **tools**: Fail cleanly when Generator isn't a torch.nn.Module
  ([#214](https://github.com/gioelemo/EngiAI/pull/214),
  [`056f2d7`](https://github.com/gioelemo/EngiAI/commit/056f2d745b6753e206a4eb55d4667588649943b1))

- **tools**: Fall back to stdout when local dryrun's stderr is empty
  ([#223](https://github.com/gioelemo/EngiAI/pull/223),
  [`26ba6ee`](https://github.com/gioelemo/EngiAI/commit/26ba6ee2de91f165b82917ed1c11c344432e87c7))

- **tools**: Force single-worker local dryrun to dodge the macos spawn dataloader crash
  ([#309](https://github.com/gioelemo/EngiAI/pull/309),
  [`138bfc6`](https://github.com/gioelemo/EngiAI/commit/138bfc654a0c9b7a60bd82c668bb37dd3c6c68db))

- **tools**: Guard dotfile filenames + add write->generate handoff test
  ([#224](https://github.com/gioelemo/EngiAI/pull/224),
  [`19c2fca`](https://github.com/gioelemo/EngiAI/commit/19c2fca33fbd0735ae8fa624507b3e2a0dd4592f))

- **tools**: Guard engibench like the other deferred dependencies
  ([#364](https://github.com/gioelemo/EngiAI/pull/364),
  [`cc8e034`](https://github.com/gioelemo/EngiAI/commit/cc8e034e626192d2ae8090c2c828e916dddf4abd))

- **tools**: Ignore `python` in comment lines in slurm sanity check
  ([#219](https://github.com/gioelemo/EngiAI/pull/219),
  [`b0ddf52`](https://github.com/gioelemo/EngiAI/commit/b0ddf520536c89666859544e8e6b16a9076207a7))

- **tools**: Mirror SLURM wrapper flags in local dryrun (--save-model etc.)
  ([#223](https://github.com/gioelemo/EngiAI/pull/223),
  [`26ba6ee`](https://github.com/gioelemo/EngiAI/commit/26ba6ee2de91f165b82917ed1c11c344432e87c7))

- **tools**: Normalize validate_slurm_script return shape
  ([#219](https://github.com/gioelemo/EngiAI/pull/219),
  [`b0ddf52`](https://github.com/gioelemo/EngiAI/commit/b0ddf520536c89666859544e8e6b16a9076207a7))

- **tools**: Normalize validate_training_script missing-file return shape
  ([#214](https://github.com/gioelemo/EngiAI/pull/214),
  [`056f2d7`](https://github.com/gioelemo/EngiAI/commit/056f2d745b6753e206a4eb55d4667588649943b1))

- **tools**: Report clean forward failure when generator returns non-Tensor
  ([#214](https://github.com/gioelemo/EngiAI/pull/214),
  [`056f2d7`](https://github.com/gioelemo/EngiAI/commit/056f2d745b6753e206a4eb55d4667588649943b1))

- **tools**: Respect user-set PYTORCH_ENABLE_MPS_FALLBACK in local dryrun
  ([#223](https://github.com/gioelemo/EngiAI/pull/223),
  [`26ba6ee`](https://github.com/gioelemo/EngiAI/commit/26ba6ee2de91f165b82917ed1c11c344432e87c7))

- **tools**: Run training from an isolated per-seed dir, not the EngiOpt clone
  ([#215](https://github.com/gioelemo/EngiAI/pull/215),
  [`1b10c39`](https://github.com/gioelemo/EngiAI/commit/1b10c39f459406364e9661074477802f5678b6ef))

- **tools**: Scope gpu_oom signature to cuda OutOfMemoryError
  ([#219](https://github.com/gioelemo/EngiAI/pull/219),
  [`b0ddf52`](https://github.com/gioelemo/EngiAI/commit/b0ddf520536c89666859544e8e6b16a9076207a7))

- **tools**: Thread problem_id through _run_local_dryrun to subprocess flag
  ([#229](https://github.com/gioelemo/EngiAI/pull/229),
  [`8967de1`](https://github.com/gioelemo/EngiAI/commit/8967de14c3cf7d4b73a6fe807bfd8b239b2974ad))

- **tools**: Use UTC for versioned filename timestamp, not local time
  ([#224](https://github.com/gioelemo/EngiAI/pull/224),
  [`19c2fca`](https://github.com/gioelemo/EngiAI/commit/19c2fca33fbd0735ae8fa624507b3e2a0dd4592f))

- **tools**: Validate generator output is reshapeable, not just H/W
  ([#214](https://github.com/gioelemo/EngiAI/pull/214),
  [`056f2d7`](https://github.com/gioelemo/EngiAI/commit/056f2d745b6753e206a4eb55d4667588649943b1))

- **tools**: Validate remote_dir against shell injection in diagnose_job_failure
  ([#219](https://github.com/gioelemo/EngiAI/pull/219),
  [`b0ddf52`](https://github.com/gioelemo/EngiAI/commit/b0ddf520536c89666859544e8e6b16a9076207a7))

- **tools**: Validate script filename and problem_id against shell injection
  ([#215](https://github.com/gioelemo/EngiAI/pull/215),
  [`1b10c39`](https://github.com/gioelemo/EngiAI/commit/1b10c39f459406364e9661074477802f5678b6ef))

- **training-code**: Don't force --n-cpu in the probe (T6v2 Args lack it)
  ([#346](https://github.com/gioelemo/EngiAI/pull/346),
  [`f577586`](https://github.com/gioelemo/EngiAI/commit/f577586a98df664ff100a84dd69b32a6c078ff26))

- **training-code**: Ensure the mmd-only eval creates its output dir
  ([#343](https://github.com/gioelemo/EngiAI/pull/343),
  [`b33aabd`](https://github.com/gioelemo/EngiAI/commit/b33aabdafb65ba0a0c3bebc901dd5eea6b552df3))

- **training-code**: Make the portability probe's number citation-grade
  ([#346](https://github.com/gioelemo/EngiAI/pull/346),
  [`f577586`](https://github.com/gioelemo/EngiAI/commit/f577586a98df664ff100a84dd69b32a6c078ff26))

- **training-code**: Update the now-stale missing-baseline scorer test
  ([#345](https://github.com/gioelemo/EngiAI/pull/345),
  [`0c7563d`](https://github.com/gioelemo/EngiAI/commit/0c7563d48f92fb631a707bc929188b934db58bd2))

- **training-code**: Validate algorithm is a safe path segment in baseline lookup
  ([#340](https://github.com/gioelemo/EngiAI/pull/340),
  [`18593f8`](https://github.com/gioelemo/EngiAI/commit/18593f8d85f80f22979e3a1555561c81dd1773c1))

- **training-code**: Validate problem_type is a safe path segment
  ([#340](https://github.com/gioelemo/EngiAI/pull/340),
  [`18593f8`](https://github.com/gioelemo/EngiAI/commit/18593f8d85f80f22979e3a1555561c81dd1773c1))

- **training-code**: Validate the harness-injected problem_id override
  ([#339](https://github.com/gioelemo/EngiAI/pull/339),
  [`2a77927`](https://github.com/gioelemo/EngiAI/commit/2a779277be946b7848fa7afda22a660ddd21febb))

- **training-code-gen**: Skip the design-shape numel check for pixelcnn
  ([#241](https://github.com/gioelemo/EngiAI/pull/241),
  [`f3526ad`](https://github.com/gioelemo/EngiAI/commit/f3526adf2e3c49300fb34189b101ce4087638761))

- **ui**: Address review findings on the voice provider registry
  ([#395](https://github.com/gioelemo/EngiAI/pull/395),
  [`31766a8`](https://github.com/gioelemo/EngiAI/commit/31766a8b020a9bd54cf2d51b0261c70a76b50cbf))

- **ui**: Adopt the bidirectional excalidraw component
  ([#380](https://github.com/gioelemo/EngiAI/pull/380),
  [`817d787`](https://github.com/gioelemo/EngiAI/commit/817d78713984adf367f30908f5a27c70eee26dcd))

- **ui**: Bound local model response latency ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **ui**: Close the empty-canvas warning on the legacy path
  ([#380](https://github.com/gioelemo/EngiAI/pull/380),
  [`817d787`](https://github.com/gioelemo/EngiAI/commit/817d78713984adf367f30908f5a27c70eee26dcd))

- **ui**: Correct the conversation message_count
  ([#362](https://github.com/gioelemo/EngiAI/pull/362),
  [`89a7420`](https://github.com/gioelemo/EngiAI/commit/89a74206a4f42d6c6b3260416519aaa3b48a69ae))

- **ui**: Correct the conversation message_count
  ([#361](https://github.com/gioelemo/EngiAI/pull/361),
  [`9062704`](https://github.com/gioelemo/EngiAI/commit/90627047148a70758c972d4d3a458d22186ec7b8))

- **ui**: Correct the conversation message_count
  ([#360](https://github.com/gioelemo/EngiAI/pull/360),
  [`79897fc`](https://github.com/gioelemo/EngiAI/commit/79897fc6f21e37c5b6aee4acfe13b7556d4ba217))

- **ui**: Keep recount from reordering conversations, and coerce null counts
  ([#360](https://github.com/gioelemo/EngiAI/pull/360),
  [`79897fc`](https://github.com/gioelemo/EngiAI/commit/79897fc6f21e37c5b6aee4acfe13b7556d4ba217))

- **ui**: Make a failed conversation load recoverable instead of fatal
  ([#362](https://github.com/gioelemo/EngiAI/pull/362),
  [`89a7420`](https://github.com/gioelemo/EngiAI/commit/89a74206a4f42d6c6b3260416519aaa3b48a69ae))

- **ui**: Make a failed conversation load recoverable instead of fatal
  ([#361](https://github.com/gioelemo/EngiAI/pull/361),
  [`9062704`](https://github.com/gioelemo/EngiAI/commit/90627047148a70758c972d4d3a458d22186ec7b8))

- **ui**: Make the confirmation offset fallback lazy and consistent
  ([#359](https://github.com/gioelemo/EngiAI/pull/359),
  [`69ab984`](https://github.com/gioelemo/EngiAI/commit/69ab984a818f19bdd6fb2a20838d5842f222cbca))

- **ui**: Pull the canvas after every resume path
  ([#382](https://github.com/gioelemo/EngiAI/pull/382),
  [`cbf6656`](https://github.com/gioelemo/EngiAI/commit/cbf6656dcccb8cfbf55665b0314e9f0f2720ea4a))

- **ui**: Scope the confirmation message offset to its chat
  ([#362](https://github.com/gioelemo/EngiAI/pull/362),
  [`89a7420`](https://github.com/gioelemo/EngiAI/commit/89a74206a4f42d6c6b3260416519aaa3b48a69ae))

- **ui**: Scope the confirmation message offset to its chat
  ([#361](https://github.com/gioelemo/EngiAI/pull/361),
  [`9062704`](https://github.com/gioelemo/EngiAI/commit/90627047148a70758c972d4d3a458d22186ec7b8))

- **ui**: Scope the confirmation message offset to its chat
  ([#359](https://github.com/gioelemo/EngiAI/pull/359),
  [`69ab984`](https://github.com/gioelemo/EngiAI/commit/69ab984a818f19bdd6fb2a20838d5842f222cbca))

- **ui**: Show agent drawings on the whiteboard
  ([#382](https://github.com/gioelemo/EngiAI/pull/382),
  [`cbf6656`](https://github.com/gioelemo/EngiAI/commit/cbf6656dcccb8cfbf55665b0314e9f0f2720ea4a))

- **ui**: Stop a chat sync discarding the live whiteboard
  ([#383](https://github.com/gioelemo/EngiAI/pull/383),
  [`5105e7c`](https://github.com/gioelemo/EngiAI/commit/5105e7c54b35bbe2a0be3ea65a34b6f1b27e1a0f))

- **ui**: Stop reloading every chat on a pin click
  ([#362](https://github.com/gioelemo/EngiAI/pull/362),
  [`89a7420`](https://github.com/gioelemo/EngiAI/commit/89a74206a4f42d6c6b3260416519aaa3b48a69ae))

- **ui**: Stop reloading every chat on a pin click
  ([#361](https://github.com/gioelemo/EngiAI/pull/361),
  [`9062704`](https://github.com/gioelemo/EngiAI/commit/90627047148a70758c972d4d3a458d22186ec7b8))

- **ui**: Stop reloading every chat on a pin click
  ([#358](https://github.com/gioelemo/EngiAI/pull/358),
  [`a82a0e9`](https://github.com/gioelemo/EngiAI/commit/a82a0e910c79b28bfce414345b3f78d2dc1cc941))

### Features

- Add arXiv build pipeline from IDETC revision
  ([`d0d396b`](https://github.com/gioelemo/EngiAI/commit/d0d396bffbc86ce3216b3b8173944c827fcde296))

- Add GPU demo inference path ([#189](https://github.com/gioelemo/EngiAI/pull/189),
  [`cca2ad9`](https://github.com/gioelemo/EngiAI/commit/cca2ad9b4e75aa6d2eea70e53c53378a65261f19))

- Add keyless DuckDuckGo web search ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- Secure Euler access for the shared lab deployment
  ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- Select cpu/gpu compose variants by flag, and add a gpu rag service
  ([#390](https://github.com/gioelemo/EngiAI/pull/390),
  [`3a373cb`](https://github.com/gioelemo/EngiAI/commit/3a373cb2a7c692395c20168a8589e19cb93d3e71))

- Support per-figure scale overrides in build_arxiv
  ([`a1cb869`](https://github.com/gioelemo/EngiAI/commit/a1cb869bd7cffe989e4846714d28fb9bbe42117e))

- **agents**: Add the whiteboard agent ([#381](https://github.com/gioelemo/EngiAI/pull/381),
  [`b25fdd6`](https://github.com/gioelemo/EngiAI/commit/b25fdd67340d54afffb557f5a26b09a5e099301f))

- **agents**: Harden training_code loop — salvage trials, cancel orphan jobs, force-finalize
  ([#279](https://github.com/gioelemo/EngiAI/pull/279),
  [`964f17f`](https://github.com/gioelemo/EngiAI/commit/964f17f63a785f8a0bd6b7276331ffac421989a5))

- **agents**: Salvage recursion-limit trials, cancel orphan jobs, force-finalize on budget
  ([#279](https://github.com/gioelemo/EngiAI/pull/279),
  [`964f17f`](https://github.com/gioelemo/EngiAI/commit/964f17f63a785f8a0bd6b7276331ffac421989a5))

- **agents**: Wire training-code workflow tools into HPCAgent
  ([#220](https://github.com/gioelemo/EngiAI/pull/220),
  [`01dc84d`](https://github.com/gioelemo/EngiAI/commit/01dc84d8315fd6b1096e20bb670855f4ed88bb15))

- **baselines**: Add photonics2d v1 cgan baselines for seeds 1-5
  ([`799213a`](https://github.com/gioelemo/EngiAI/commit/799213aca44a27c46f30642e15dfd922dbfce064))

- **benchmarks**: Add AlgorithmContract + auto-introspected ALGORITHM_MANIFEST
  ([#225](https://github.com/gioelemo/EngiAI/pull/225),
  [`8ba8c6a`](https://github.com/gioelemo/EngiAI/commit/8ba8c6aa11a248b17c7c5fb91e1da036d437fd33))

- **benchmarks**: Add cgan_cnn_2d cross-check to dcgan spike
  ([#206](https://github.com/gioelemo/EngiAI/pull/206),
  [`00e87c7`](https://github.com/gioelemo/EngiAI/commit/00e87c7d46e72b3ae28e9995d3fbdcd348a63369))

- **benchmarks**: Add cgan_cnn_2d source-of-truth template for the blanker
  ([#211](https://github.com/gioelemo/EngiAI/pull/211),
  [`5a044b5`](https://github.com/gioelemo/EngiAI/commit/5a044b55a43bded57dbd9b6ba6c82a4d4893f143))

- **benchmarks**: Add diffusion B9 sample() region for functional tiers
  ([#324](https://github.com/gioelemo/EngiAI/pull/324),
  [`bf70998`](https://github.com/gioelemo/EngiAI/commit/bf7099818d8a614dd76d281fc4422053042700c3))

- **benchmarks**: Add diffusion B9 sample() region for functional tiers
  ([#323](https://github.com/gioelemo/EngiAI/pull/323),
  [`8117ecf`](https://github.com/gioelemo/EngiAI/commit/8117ecf9d2e11870604f9801c499fa7b889f5268))

- **benchmarks**: Add diffusion t4-func/t5-func functional tiers
  ([#324](https://github.com/gioelemo/EngiAI/pull/324),
  [`bf70998`](https://github.com/gioelemo/EngiAI/commit/bf7099818d8a614dd76d281fc4422053042700c3))

- **benchmarks**: Add diffusion_2d_cond as a selectable training-code algorithm
  ([#259](https://github.com/gioelemo/EngiAI/pull/259),
  [`70c9a8e`](https://github.com/gioelemo/EngiAI/commit/70c9a8e92a530a011a96ddb4b2dff79b82c06b79))

- **benchmarks**: Add DiffusionHandler so diffusion_2d_cond passes all four contracts
  ([#231](https://github.com/gioelemo/EngiAI/pull/231),
  [`b6c7349`](https://github.com/gioelemo/EngiAI/commit/b6c7349d9ec5979c09be3fa9cc3e5077bb54fa72))

- **benchmarks**: Add gpt-5.4 (full-size) to v4 cross-model comparison
  ([#206](https://github.com/gioelemo/EngiAI/pull/206),
  [`00e87c7`](https://github.com/gioelemo/EngiAI/commit/00e87c7d46e72b3ae28e9995d3fbdcd348a63369))

- **benchmarks**: Add ProblemContract + PROBLEM_MANIFEST, generalise validate() beyond beams2d
  ([#227](https://github.com/gioelemo/EngiAI/pull/227),
  [`1aba787`](https://github.com/gioelemo/EngiAI/commit/1aba78755c4b2642a5fdd18c6c4fe6332628844e))

- **benchmarks**: Add VqganHandler so vqgan passes all four contracts
  ([#232](https://github.com/gioelemo/EngiAI/pull/232),
  [`58ae2fd`](https://github.com/gioelemo/EngiAI/commit/58ae2fdfb1240c24df0080979ef83d1229612e31))

- **benchmarks**: Anti-cheat v2 — gate functional model_quality on a degenerate sampler
  ([#286](https://github.com/gioelemo/EngiAI/pull/286),
  [`8ef2434`](https://github.com/gioelemo/EngiAI/commit/8ef24345a0a0d6520840c6b6897deaa7c276987d))

- **benchmarks**: Backfill self-correction budget columns for pre-#277 cells
  ([#278](https://github.com/gioelemo/EngiAI/pull/278),
  [`aaa4d47`](https://github.com/gioelemo/EngiAI/commit/aaa4d47372e79f8066f0278df09ecd5fa2f1c3a9))

- **benchmarks**: Build algorithm contracts from engiopt's declared facts
  ([`8fb5a2a`](https://github.com/gioelemo/EngiAI/commit/8fb5a2a7f5a3d34e2c6a087c5a876b674a23e323))

- **benchmarks**: Calibrate model_quality against the per-seed baseline mmd
  ([#313](https://github.com/gioelemo/EngiAI/pull/313),
  [`fec4404`](https://github.com/gioelemo/EngiAI/commit/fec4404b537824b87256b1ffbd156440f28c0979))

- **benchmarks**: Center-crop cgan_cnn output to design_shape so 3D generators validate
  ([#236](https://github.com/gioelemo/EngiAI/pull/236),
  [`519a7c9`](https://github.com/gioelemo/EngiAI/commit/519a7c958dd8c0834858233a79cc5d8836ccbbaa))

- **benchmarks**: Cgan_2d + gan_cnn_2d pass all four contracts via CGanMlpHandler + GanCnnHandler
  ([#237](https://github.com/gioelemo/EngiAI/pull/237),
  [`bd0bc41`](https://github.com/gioelemo/EngiAI/commit/bd0bc41399172b32a81a74ffc180318f6d806602))

- **benchmarks**: Cgan_vae passes all four contracts via VaeHandler
  ([#238](https://github.com/gioelemo/EngiAI/pull/238),
  [`78d54b2`](https://github.com/gioelemo/EngiAI/commit/78d54b2e28dccfe5eb46ffa77ad417faa644c86e))

- **benchmarks**: Clear error when the source-of-truth template is missing
  ([#212](https://github.com/gioelemo/EngiAI/pull/212),
  [`1a063cf`](https://github.com/gioelemo/EngiAI/commit/1a063cf25aa684beee54b6ebefb360a78ab37f84))

- **benchmarks**: Close the engiopt handler grid with PixelCnnHandler + Diffusion1dHandler
  ([#241](https://github.com/gioelemo/EngiAI/pull/241),
  [`f3526ad`](https://github.com/gioelemo/EngiAI/commit/f3526adf2e3c49300fb34189b101ce4087638761))

- **benchmarks**: Code-novelty diagnostic for the T6 open-synthesis tier
  ([#294](https://github.com/gioelemo/EngiAI/pull/294),
  [`d853924`](https://github.com/gioelemo/EngiAI/commit/d853924ec99df5a82e67974593850525fa6942ab))

- **benchmarks**: Cross-file contract validator for training-code-gen
  ([#207](https://github.com/gioelemo/EngiAI/pull/207),
  [`ae20f24`](https://github.com/gioelemo/EngiAI/commit/ae20f24dfc633894d417e93640f675d8c315c579))

- **benchmarks**: Cross-model check (gpt-5.4-mini) on dcgan + cgan spikes
  ([#206](https://github.com/gioelemo/EngiAI/pull/206),
  [`00e87c7`](https://github.com/gioelemo/EngiAI/commit/00e87c7d46e72b3ae28e9995d3fbdcd348a63369))

- **benchmarks**: Dcgan + cgan t5 feasibility spike (go decision)
  ([#206](https://github.com/gioelemo/EngiAI/pull/206),
  [`00e87c7`](https://github.com/gioelemo/EngiAI/commit/00e87c7d46e72b3ae28e9995d3fbdcd348a63369))

- **benchmarks**: Dcgan feasibility spike for journal-extension t5 gate
  ([#206](https://github.com/gioelemo/EngiAI/pull/206),
  [`00e87c7`](https://github.com/gioelemo/EngiAI/commit/00e87c7d46e72b3ae28e9995d3fbdcd348a63369))

- **benchmarks**: DiffusionHandler + diffusion_2d_cond passes all four contracts
  ([#231](https://github.com/gioelemo/EngiAI/pull/231),
  [`b6c7349`](https://github.com/gioelemo/EngiAI/commit/b6c7349d9ec5979c09be3fa9cc3e5077bb54fa72))

- **benchmarks**: Extract_data self-heals self-correction budget columns for pre-#277 cells
  ([#278](https://github.com/gioelemo/EngiAI/pull/278),
  [`aaa4d47`](https://github.com/gioelemo/EngiAI/commit/aaa4d47372e79f8066f0278df09ecd5fa2f1c3a9))

- **benchmarks**: Functional tiers (t4-func/t5-func) wiring the agent-authored sampler
  ([#284](https://github.com/gioelemo/EngiAI/pull/284),
  [`5e68ced`](https://github.com/gioelemo/EngiAI/commit/5e68cedd85012c12bc98eb4f74dad04c1b5de597))

- **benchmarks**: Functional-eval core — score the agent's own sampler via a fixed oracle
  ([#282](https://github.com/gioelemo/EngiAI/pull/282),
  [`3c3f775`](https://github.com/gioelemo/EngiAI/commit/3c3f775024fc3623db8b0a5b19ff6aac244b2ab4))

- **benchmarks**: Functional-track sample() contract + fast validation gate
  ([#283](https://github.com/gioelemo/EngiAI/pull/283),
  [`3882914`](https://github.com/gioelemo/EngiAI/commit/388291411df56638fbb1e4c44e042ca58691c341))

- **benchmarks**: Gan_1d + cgan_1d pass all four contracts via auto-detected normalizer threading
  ([#239](https://github.com/gioelemo/EngiAI/pull/239),
  [`64256b6`](https://github.com/gioelemo/EngiAI/commit/64256b677f162e856f723d6d8745bfa98a4d2b2f))

- **benchmarks**: Gan_bezier passes all four contracts via GanBezierHandler
  ([#240](https://github.com/gioelemo/EngiAI/pull/240),
  [`13f696e`](https://github.com/gioelemo/EngiAI/commit/13f696e3a21525f54ade103f0833e3fe31da8519))

- **benchmarks**: Let ContractOverride set conditioning_layout; diffusion uses seq_3d
  ([#322](https://github.com/gioelemo/EngiAI/pull/322),
  [`9659d70`](https://github.com/gioelemo/EngiAI/commit/9659d70e87420def7af2a913730a1ae1e698316f))

- **benchmarks**: Make the validate path v2-aware (pr4b)
  ([#305](https://github.com/gioelemo/EngiAI/pull/305),
  [`612a63f`](https://github.com/gioelemo/EngiAI/commit/612a63fd3610943da7841e4106cc841c17616a5b))

- **benchmarks**: Per-cell wandb project isolation for the training-code matrix
  ([#299](https://github.com/gioelemo/EngiAI/pull/299),
  [`2a74924`](https://github.com/gioelemo/EngiAI/commit/2a749244eed472e6938a7bbe1a716e82031a6442))

- **benchmarks**: Per-family handler abstraction + validate gan_2d
  ([#228](https://github.com/gioelemo/EngiAI/pull/228),
  [`946ea37`](https://github.com/gioelemo/EngiAI/commit/946ea3737b07267de1b2fd715a19843a438cb4fd))

- **benchmarks**: Per-family handler abstraction, validate gan_2d alongside cgan_cnn_2d
  ([#228](https://github.com/gioelemo/EngiAI/pull/228),
  [`946ea37`](https://github.com/gioelemo/EngiAI/commit/946ea3737b07267de1b2fd715a19843a438cb4fd))

- **benchmarks**: Per-trial job-submission budget + resolved@k for training_code
  ([#277](https://github.com/gioelemo/EngiAI/pull/277),
  [`5814481`](https://github.com/gioelemo/EngiAI/commit/58144818cfc4131eaf740f452c090b247f512887))

- **benchmarks**: Preflight baseline coverage before a grid burns gpu hours
  ([#394](https://github.com/gioelemo/EngiAI/pull/394),
  [`410216e`](https://github.com/gioelemo/EngiAI/commit/410216edf763e96edc9200410d6bce657a1486ea))

- **benchmarks**: Preserve the b2 dataloader in all tiers so agents don't author slow loaders
  ([#310](https://github.com/gioelemo/EngiAI/pull/310),
  [`db57d57`](https://github.com/gioelemo/EngiAI/commit/db57d573fdb578fa862c44b2ea8051a6bfdf1757))

- **benchmarks**: ProblemContract + PROBLEM_MANIFEST — validate() generalises beyond beams2d
  ([#227](https://github.com/gioelemo/EngiAI/pull/227),
  [`1aba787`](https://github.com/gioelemo/EngiAI/commit/1aba78755c4b2642a5fdd18c6c4fe6332628844e))

- **benchmarks**: Register training_code_beams2d in problem registry
  ([#209](https://github.com/gioelemo/EngiAI/pull/209),
  [`57f09a8`](https://github.com/gioelemo/EngiAI/commit/57f09a8734498b610b91422adf6657098f839f36))

- **benchmarks**: Reproducible training-code baseline generator + readme
  ([#321](https://github.com/gioelemo/EngiAI/pull/321),
  [`909a351`](https://github.com/gioelemo/EngiAI/commit/909a351a492d795f67b0c284c2eddd67226560b2))

- **benchmarks**: Route check_signature + check_checkpoint through construct_model
  ([#230](https://github.com/gioelemo/EngiAI/pull/230),
  [`108e559`](https://github.com/gioelemo/EngiAI/commit/108e5597e5e4555bc4c62315503c26df96fb3a79))

- **benchmarks**: Route check_signature + check_checkpoint through family-aware construct_model
  ([#230](https://github.com/gioelemo/EngiAI/pull/230),
  [`108e559`](https://github.com/gioelemo/EngiAI/commit/108e5597e5e4555bc4c62315503c26df96fb3a79))

- **benchmarks**: Scaffold training_code_beams2d prompt generator
  ([#208](https://github.com/gioelemo/EngiAI/pull/208),
  [`880b884`](https://github.com/gioelemo/EngiAI/commit/880b8840821dfd457c20a3b77b8acda2bf5fdc42))

- **benchmarks**: Single-source region blanker for training_code_beams2d
  ([#210](https://github.com/gioelemo/EngiAI/pull/210),
  [`d78a24f`](https://github.com/gioelemo/EngiAI/commit/d78a24f9ec87772394406274a2174c17e50a2065))

- **benchmarks**: Surface model_quality_graded + baseline_mmd in extracted csv
  ([#313](https://github.com/gioelemo/EngiAI/pull/313),
  [`fec4404`](https://github.com/gioelemo/EngiAI/commit/fec4404b537824b87256b1ffbd156440f28c0979))

- **benchmarks**: T6 "open synthesis" tier — author a novel algorithm from a spec
  ([#293](https://github.com/gioelemo/EngiAI/pull/293),
  [`e111105`](https://github.com/gioelemo/EngiAI/commit/e111105c764f6af6d51e01719abd076bf64064aa))

- **benchmarks**: T6 v2 agent-declared interface schema + static parser
  ([#301](https://github.com/gioelemo/EngiAI/pull/301),
  [`8c1a501`](https://github.com/gioelemo/EngiAI/commit/8c1a501475db7dcde19d1d8e7848261940e07063))

- **benchmarks**: T6 v2 conditioning router + sample-arg adapter (pr3)
  ([#303](https://github.com/gioelemo/EngiAI/pull/303),
  [`a122c98`](https://github.com/gioelemo/EngiAI/commit/a122c98a632e62811689889dfcc80ee8ce0a479e))

- **benchmarks**: T6 v2 manifest-free contract resolution (PR2)
  ([#302](https://github.com/gioelemo/EngiAI/pull/302),
  [`169c766`](https://github.com/gioelemo/EngiAI/commit/169c7662baa9c35599cd9298043f9e55e15eb1ce))

- **benchmarks**: T6 v2 manifest-free contract resolution in functional eval
  ([#302](https://github.com/gioelemo/EngiAI/pull/302),
  [`169c766`](https://github.com/gioelemo/EngiAI/commit/169c7662baa9c35599cd9298043f9e55e15eb1ce))

- **benchmarks**: T6 v2 — AgentContract schema + static parser (PR1)
  ([#301](https://github.com/gioelemo/EngiAI/pull/301),
  [`8c1a501`](https://github.com/gioelemo/EngiAI/commit/8c1a501475db7dcde19d1d8e7848261940e07063))

- **benchmarks**: T6 — log generated designs to the wandb UI for novel models
  ([#297](https://github.com/gioelemo/EngiAI/pull/297),
  [`978485d`](https://github.com/gioelemo/EngiAI/commit/978485de8f2c044c6354abb533b47dd46edb44d8))

- **benchmarks**: T6 — match engiopt's exact designs view (5x5 titled 25-grid + progression)
  ([#297](https://github.com/gioelemo/EngiAI/pull/297),
  [`978485d`](https://github.com/gioelemo/EngiAI/commit/978485de8f2c044c6354abb533b47dd46edb44d8))

- **benchmarks**: T6 — name the wandb run by an agent-declared algo_label
  ([#296](https://github.com/gioelemo/EngiAI/pull/296),
  [`a27f1c0`](https://github.com/gioelemo/EngiAI/commit/a27f1c064b015031be464d25f0d51288ae2a30ae))

- **benchmarks**: T6 — provide the I/O harness so the agent authors only the algorithm
  ([#295](https://github.com/gioelemo/EngiAI/pull/295),
  [`a0b3749`](https://github.com/gioelemo/EngiAI/commit/a0b37491d95878ecc03b923563be4ece0b063b2d))

- **benchmarks**: T6v2 prompt tier (agent-declared interface)
  ([#306](https://github.com/gioelemo/EngiAI/pull/306),
  [`4d5dda8`](https://github.com/gioelemo/EngiAI/commit/4d5dda80e4e607b0128a3ad53804a09a8d0fac9f))

- **benchmarks**: Task_completion workflow-steps check for training_code (mirrors hpc-train)
  ([#269](https://github.com/gioelemo/EngiAI/pull/269),
  [`d3573ed`](https://github.com/gioelemo/EngiAI/commit/d3573ed50556c8087db32c5f090f91762c67c8ee))

- **benchmarks**: Thread --algorithm through run_full_benchmark
  ([#320](https://github.com/gioelemo/EngiAI/pull/320),
  [`6d2b890`](https://github.com/gioelemo/EngiAI/commit/6d2b890bbc8fa7103f3928e4d25b9184af53d013))

- **benchmarks**: Tighten dcgan spike skeleton + add v3 minimal run
  ([#206](https://github.com/gioelemo/EngiAI/pull/206),
  [`00e87c7`](https://github.com/gioelemo/EngiAI/commit/00e87c7d46e72b3ae28e9995d3fbdcd348a63369))

- **benchmarks**: V4 dcgan skeleton with family anchor (validates hypothesis)
  ([#206](https://github.com/gioelemo/EngiAI/pull/206),
  [`00e87c7`](https://github.com/gioelemo/EngiAI/commit/00e87c7d46e72b3ae28e9995d3fbdcd348a63369))

- **benchmarks**: Validate --algorithm/--parallel in the baseline generator
  ([#321](https://github.com/gioelemo/EngiAI/pull/321),
  [`909a351`](https://github.com/gioelemo/EngiAI/commit/909a351a492d795f67b0c284c2eddd67226560b2))

- **benchmarks**: Wire diffusion_2d_cond through the training-code eval harness
  ([#260](https://github.com/gioelemo/EngiAI/pull/260),
  [`54326df`](https://github.com/gioelemo/EngiAI/commit/54326df327ac9d00cdbc8229774cac9504ee46c9))

- **benchmarks**: Wire generate_prompts to the blanker (real per-tier prompts)
  ([#212](https://github.com/gioelemo/EngiAI/pull/212),
  [`1a063cf`](https://github.com/gioelemo/EngiAI/commit/1a063cf25aa684beee54b6ebefb360a78ab37f84))

- **benchmarks**: Wire generate_prompts to the blanker for real per-tier prompts
  ([#212](https://github.com/gioelemo/EngiAI/pull/212),
  [`1a063cf`](https://github.com/gioelemo/EngiAI/commit/1a063cf25aa684beee54b6ebefb360a78ab37f84))

- **demo**: Add gpu inference demo variant ([#189](https://github.com/gioelemo/EngiAI/pull/189),
  [`cca2ad9`](https://github.com/gioelemo/EngiAI/commit/cca2ad9b4e75aa6d2eea70e53c53378a65261f19))

- **engibench**: Adopt photonics2d v1 and drop the beta workaround
  ([#406](https://github.com/gioelemo/EngiAI/pull/406),
  [`7ed44fa`](https://github.com/gioelemo/EngiAI/commit/7ed44fa96ae3056f267582af0bb69dbb4eebd01a))

- **figure**: Emit multi-model novel-design panel; bump paper submodule
  ([`df30657`](https://github.com/gioelemo/EngiAI/commit/df30657e7f524725cd725671489d50c42cb5175c))

- **hpc**: Add least-privilege Euler broker ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **hpc**: Train hpc_train jobs from the in-repo reference templates
  ([`82a20dd`](https://github.com/gioelemo/EngiAI/commit/82a20dda9e4f813dcb389681728485ce2b22170f))

- **logging**: Configure the harness, surface silent failures, retire the log shims
  ([#365](https://github.com/gioelemo/EngiAI/pull/365),
  [`0326c25`](https://github.com/gioelemo/EngiAI/commit/0326c2504d7a54c06c5483509de03d393b9fce59))

- **macos-app**: Vendor the EngiAI macOS launcher into the repo
  ([#436](https://github.com/gioelemo/EngiAI/pull/436),
  [`eb16c75`](https://github.com/gioelemo/EngiAI/commit/eb16c75556c9304b58c927d15ade3bbb9fea6977))

- **mmore**: Add a gpu override for the rag service
  ([#390](https://github.com/gioelemo/EngiAI/pull/390),
  [`3a373cb`](https://github.com/gioelemo/EngiAI/commit/3a373cb2a7c692395c20168a8589e19cb93d3e71))

- **mmore**: Add a reproducible rag index build
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **mmore**: Migrate rag to the official upstream v2 image
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **mmore**: Run the upstream v2 image from ghcr
  ([#350](https://github.com/gioelemo/EngiAI/pull/350),
  [`1fa5214`](https://github.com/gioelemo/EngiAI/commit/1fa5214da2ebdf662fa3777c96f9566130e72876))

- **photonics**: Extend training-code baseline and grid to ten seeds
  ([`87efcbc`](https://github.com/gioelemo/EngiAI/commit/87efcbc6c693010d2db4d28dd1557512bfcb4c21))

- **plots**: Add gray beams2d comparison rows to non-beams2d tc table
  ([`7708a11`](https://github.com/gioelemo/EngiAI/commit/7708a11a4949c6b77e8f7df5ecab9ae94d2bde2a))

- **plots**: Add T1 (IDETC hpc-train) to the tier-explainer ladder
  ([#281](https://github.com/gioelemo/EngiAI/pull/281),
  [`5a58b19`](https://github.com/gioelemo/EngiAI/commit/5a58b19c66b842b6ca42d4002df94b44b0549d25))

- **plots**: Add T5 "whole module" variant of the tier explainer
  ([#280](https://github.com/gioelemo/EngiAI/pull/280),
  [`5e4e2d3`](https://github.com/gioelemo/EngiAI/commit/5e4e2d307e62e6932cdb835c4ca4806ffeb2e585))

- **plots**: Add T6 open-synthesis preview to the tier ladder
  ([#281](https://github.com/gioelemo/EngiAI/pull/281),
  [`5a58b19`](https://github.com/gioelemo/EngiAI/commit/5a58b19c66b842b6ca42d4002df94b44b0549d25))

- **plots**: Add training-code violin/two-track figures and table generator
  ([#331](https://github.com/gioelemo/EngiAI/pull/331),
  [`98a41db`](https://github.com/gioelemo/EngiAI/commit/98a41db37ca8ca2428992ec8101e7ac25129df98))

- **plots**: Add two-track eval view (pipeline vs model-quality)
  ([#280](https://github.com/gioelemo/EngiAI/pull/280),
  [`5e4e2d3`](https://github.com/gioelemo/EngiAI/commit/5e4e2d307e62e6932cdb835c4ca4806ffeb2e585))

- **plots**: Generalize training-code table and figure to a tier subset
  ([`6283f4f`](https://github.com/gioelemo/EngiAI/commit/6283f4fe41cac8bb3be5b39694acedfc42f7c241))

- **plots**: Generate tool-calling tables instead of heatmaps
  ([#387](https://github.com/gioelemo/EngiAI/pull/387),
  [`9732beb`](https://github.com/gioelemo/EngiAI/commit/9732beb14711b1997b5d34daf2d6fd82de7bde01))

- **plots**: Guard tc_two_track empty cells + no-data message
  ([#325](https://github.com/gioelemo/EngiAI/pull/325),
  [`3173f56`](https://github.com/gioelemo/EngiAI/commit/3173f5689ee41a941afb4fa0ca7c712419cd456b))

- **plots**: Model-quality figure as per-seed violins
  ([#317](https://github.com/gioelemo/EngiAI/pull/317),
  [`adacc82`](https://github.com/gioelemo/EngiAI/commit/adacc82f495b309841b9af1d89a6c43bb6c4ab50))

- **plots**: Parameterize training-code plot scripts by algorithm
  ([#325](https://github.com/gioelemo/EngiAI/pull/325),
  [`3173f56`](https://github.com/gioelemo/EngiAI/commit/3173f5689ee41a941afb4fa0ca7c712419cd456b))

- **plots**: Reproducible training-code grid result figures
  ([#317](https://github.com/gioelemo/EngiAI/pull/317),
  [`adacc82`](https://github.com/gioelemo/EngiAI/commit/adacc82f495b309841b9af1d89a6c43bb6c4ab50))

- **plots**: Single-panel score grid for direct model comparison
  ([#280](https://github.com/gioelemo/EngiAI/pull/280),
  [`5e4e2d3`](https://github.com/gioelemo/EngiAI/commit/5e4e2d307e62e6932cdb835c4ca4806ffeb2e585))

- **plots**: Training_code_beams2d results figures + tier explainer
  ([#280](https://github.com/gioelemo/EngiAI/pull/280),
  [`5e4e2d3`](https://github.com/gioelemo/EngiAI/commit/5e4e2d307e62e6932cdb835c4ca4806ffeb2e585))

- **portability**: Harvest trained-only t6v2 scripts from run logs
  ([`73f584f`](https://github.com/gioelemo/EngiAI/commit/73f584f277d3e974af7848eb63d4a9c65ed2e287))

- **prusa**: Gate hardware-moving printer tools behind human confirmation
  ([#423](https://github.com/gioelemo/EngiAI/pull/423),
  [`81e2f53`](https://github.com/gioelemo/EngiAI/commit/81e2f53ba551cfcc065a700edd97e312dcd4d069))

- **prusa**: Install PrusaSlicer in the MCP image and mount outputs
  ([#423](https://github.com/gioelemo/EngiAI/pull/423),
  [`81e2f53`](https://github.com/gioelemo/EngiAI/commit/81e2f53ba551cfcc065a700edd97e312dcd4d069))

- **prusa**: Migrate to mcp python sdk v2 ([#353](https://github.com/gioelemo/EngiAI/pull/353),
  [`042f5c9`](https://github.com/gioelemo/EngiAI/commit/042f5c9a5e6a70437a9a55653c64c36b02f41701))

- **prusa**: Switch MCP server to OAuth2 PKCE, drop Playwright image deps
  ([`29e7c6f`](https://github.com/gioelemo/EngiAI/commit/29e7c6fa7cf7a7d711be56bf6c01afa7b0131ccb))

- **scorers**: Add training_code scorer + wire into evaluate_agent dispatch
  ([#221](https://github.com/gioelemo/EngiAI/pull/221),
  [`97ed797`](https://github.com/gioelemo/EngiAI/commit/97ed79796d7150d5741542134297706cd7c6e72c))

- **scorers**: Add training_code scorer for training_code_beams2d benchmark
  ([#221](https://github.com/gioelemo/EngiAI/pull/221),
  [`97ed797`](https://github.com/gioelemo/EngiAI/commit/97ed79796d7150d5741542134297706cd7c6e72c))

- **scripts**: Add a live tool-calling smoke test for dependency bumps
  ([`19ef739`](https://github.com/gioelemo/EngiAI/commit/19ef739397116f92f89e74bcc0a6a58b90f9cae5))

- **scripts**: Add AHP justification for the training-code composite weights
  ([`c2f8ee3`](https://github.com/gioelemo/EngiAI/commit/c2f8ee30067aaae664b5442634276e725f3d07e7))

- **scripts**: Add novel-design extraction tool
  ([`89f4925`](https://github.com/gioelemo/EngiAI/commit/89f49257bf029f9a360af0e58c1ddf7984af797e))

- **scripts**: Add remote EngiOpt setup script for HPC
  ([#213](https://github.com/gioelemo/EngiAI/pull/213),
  [`1b7a72e`](https://github.com/gioelemo/EngiAI/commit/1b7a72ec3564af5cb0f7f00fad6005c09d03ff85))

- **scripts**: Remote EngiOpt setup script for HPC
  ([#213](https://github.com/gioelemo/EngiAI/pull/213),
  [`1b7a72e`](https://github.com/gioelemo/EngiAI/commit/1b7a72ec3564af5cb0f7f00fad6005c09d03ff85))

- **scripts**: Sync training-code prompts into the jmd paper appendix
  ([#315](https://github.com/gioelemo/EngiAI/pull/315),
  [`b66ba86`](https://github.com/gioelemo/EngiAI/commit/b66ba86e42aa676ccb1e9efc1680e452b5d72a0f))

- **services**: Add whiteboard canvas mcp server
  ([#379](https://github.com/gioelemo/EngiAI/pull/379),
  [`bd656c9`](https://github.com/gioelemo/EngiAI/commit/bd656c959112391939731256c23b3c795cd39086))

- **services**: Canvas mcp server ([#379](https://github.com/gioelemo/EngiAI/pull/379),
  [`bd656c9`](https://github.com/gioelemo/EngiAI/commit/bd656c959112391939731256c23b3c795cd39086))

- **stats**: Add benchmark grid statistics with training-code, hpc, workflow adapters
  ([#330](https://github.com/gioelemo/EngiAI/pull/330),
  [`93b7644`](https://github.com/gioelemo/EngiAI/commit/93b7644be19f3920d491be9489c72165a1fcae91))

- **stats**: Add RAG adapter and per-cell CI table
  ([#333](https://github.com/gioelemo/EngiAI/pull/333),
  [`715c751`](https://github.com/gioelemo/EngiAI/commit/715c751a46c9e14c0b95b985ed6b5df39bf29d30))

- **stats**: Emit both problems in the training-code CI table
  ([`fecaeb5`](https://github.com/gioelemo/EngiAI/commit/fecaeb5723ac9cbbd08e490be6d1711e3fc58119))

- **stl**: Migrate convert_design_to_stl to xeltofab extrude_2d backend
  ([#204](https://github.com/gioelemo/EngiAI/pull/204),
  [`46b7355`](https://github.com/gioelemo/EngiAI/commit/46b73556bddfe7d85af76d1cf7237df8849b290d))

- **tables**: Script-generate the raw-scores and stats CI tables
  ([#333](https://github.com/gioelemo/EngiAI/pull/333),
  [`715c751`](https://github.com/gioelemo/EngiAI/commit/715c751a46c9e14c0b95b985ed6b5df39bf29d30))

- **tools**: Add generate_training_slurm + reconcile benchmark workflow
  ([#215](https://github.com/gioelemo/EngiAI/pull/215),
  [`1b10c39`](https://github.com/gioelemo/EngiAI/commit/1b10c39f459406364e9661074477802f5678b6ef))

- **tools**: Add local 1-epoch dryrun check to validate_training_script
  ([#223](https://github.com/gioelemo/EngiAI/pull/223),
  [`26ba6ee`](https://github.com/gioelemo/EngiAI/commit/26ba6ee2de91f165b82917ed1c11c344432e87c7))

- **tools**: Add local-testable training-code-gen tools
  ([#214](https://github.com/gioelemo/EngiAI/pull/214),
  [`056f2d7`](https://github.com/gioelemo/EngiAI/commit/056f2d745b6753e206a4eb55d4667588649943b1))

- **tools**: Add validate_slurm_script, dryrun_training_script, diagnose_job_failure
  ([#219](https://github.com/gioelemo/EngiAI/pull/219),
  [`b0ddf52`](https://github.com/gioelemo/EngiAI/commit/b0ddf520536c89666859544e8e6b16a9076207a7))

- **tools**: Complete Euler training-code tools (validate, dryrun, diagnose)
  ([#219](https://github.com/gioelemo/EngiAI/pull/219),
  [`b0ddf52`](https://github.com/gioelemo/EngiAI/commit/b0ddf520536c89666859544e8e6b16a9076207a7))

- **tools**: Generate_training_slurm + reconcile benchmark workflow
  ([#215](https://github.com/gioelemo/EngiAI/pull/215),
  [`1b10c39`](https://github.com/gioelemo/EngiAI/commit/1b10c39f459406364e9661074477802f5678b6ef))

- **tools**: Group write_training_script iterations by subdir (e.g. prompt_style)
  ([#224](https://github.com/gioelemo/EngiAI/pull/224),
  [`19c2fca`](https://github.com/gioelemo/EngiAI/commit/19c2fca33fbd0735ae8fa624507b3e2a0dd4592f))

- **tools**: Local-testable training-code-gen tools
  ([#214](https://github.com/gioelemo/EngiAI/pull/214),
  [`056f2d7`](https://github.com/gioelemo/EngiAI/commit/056f2d745b6753e206a4eb55d4667588649943b1))

- **tools**: Version every write_training_script + advertise dryrun in HPC prompt
  ([#224](https://github.com/gioelemo/EngiAI/pull/224),
  [`19c2fca`](https://github.com/gioelemo/EngiAI/commit/19c2fca33fbd0735ae8fa624507b3e2a0dd4592f))

- **training-code**: Add a cross-problem portability probe
  ([#346](https://github.com/gioelemo/EngiAI/pull/346),
  [`f577586`](https://github.com/gioelemo/EngiAI/commit/f577586a98df664ff100a84dd69b32a6c078ff26))

- **training-code**: Add mmd-only eval for expensive-simulation problems
  ([#343](https://github.com/gioelemo/EngiAI/pull/343),
  [`b33aabd`](https://github.com/gioelemo/EngiAI/commit/b33aabdafb65ba0a0c3bebc901dd5eea6b552df3))

- **training-code**: Add photonics baseline-generation tooling
  ([#342](https://github.com/gioelemo/EngiAI/pull/342),
  [`19f17d7`](https://github.com/gioelemo/EngiAI/commit/19f17d71ae5925692d7969bebb8048dca14964a3))

- **training-code**: Categorize portability crashes (shape vs broken script)
  ([#346](https://github.com/gioelemo/EngiAI/pull/346),
  [`f577586`](https://github.com/gioelemo/EngiAI/commit/f577586a98df664ff100a84dd69b32a6c078ff26))

- **training-code**: Commit the photonics cgan per-seed baseline
  ([#344](https://github.com/gioelemo/EngiAI/pull/344),
  [`52fab33`](https://github.com/gioelemo/EngiAI/commit/52fab339ca69a6b0ae7cce0bb40a1e98166fa62a))

- **training-code**: Grade model_quality against the run's own problem baseline
  ([#340](https://github.com/gioelemo/EngiAI/pull/340),
  [`18593f8`](https://github.com/gioelemo/EngiAI/commit/18593f8d85f80f22979e3a1555561c81dd1773c1))

- **training-code**: Harness-inject problem_id for problem-agnostic prompts
  ([#339](https://github.com/gioelemo/EngiAI/pull/339),
  [`2a77927`](https://github.com/gioelemo/EngiAI/commit/2a779277be946b7848fa7afda22a660ddd21febb))

- **training-code**: Parameterize the plot/table/stats scripts by problem
  ([#345](https://github.com/gioelemo/EngiAI/pull/345),
  [`0c7563d`](https://github.com/gioelemo/EngiAI/commit/0c7563d48f92fb631a707bc929188b934db58bd2))

- **training-code**: Register problem-neutral training_code_photonics2d
  ([#341](https://github.com/gioelemo/EngiAI/pull/341),
  [`c113590`](https://github.com/gioelemo/EngiAI/commit/c11359093e9803ab5f4677889fb5a508e69135a3))

- **ui**: Add google gemini tts as a third voice provider
  ([#395](https://github.com/gioelemo/EngiAI/pull/395),
  [`31766a8`](https://github.com/gioelemo/EngiAI/commit/31766a8b020a9bd54cf2d51b0261c70a76b50cbf))

- **ui**: Add google gemini tts behind a voice provider registry
  ([#395](https://github.com/gioelemo/EngiAI/pull/395),
  [`31766a8`](https://github.com/gioelemo/EngiAI/commit/31766a8b020a9bd54cf2d51b0261c70a76b50cbf))

- **ui**: Add local model profiles ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **ui**: Keep whiteboard drawings with their conversation
  ([#383](https://github.com/gioelemo/EngiAI/pull/383),
  [`5105e7c`](https://github.com/gioelemo/EngiAI/commit/5105e7c54b35bbe2a0be3ea65a34b6f1b27e1a0f))

- **ui**: Load conversation messages on first open
  ([#362](https://github.com/gioelemo/EngiAI/pull/362),
  [`89a7420`](https://github.com/gioelemo/EngiAI/commit/89a74206a4f42d6c6b3260416519aaa3b48a69ae))

- **ui**: Load conversation messages on first open
  ([#361](https://github.com/gioelemo/EngiAI/pull/361),
  [`9062704`](https://github.com/gioelemo/EngiAI/commit/90627047148a70758c972d4d3a458d22186ec7b8))

- **ui**: Make the home page examples start a chat
  ([`27ea2ec`](https://github.com/gioelemo/EngiAI/commit/27ea2ec128683bb53f9a19f72aba6dc06a77a995))

### Performance Improvements

- **agents**: Keep the ml stack off the agent import path
  ([#364](https://github.com/gioelemo/EngiAI/pull/364),
  [`cc8e034`](https://github.com/gioelemo/EngiAI/commit/cc8e034e626192d2ae8090c2c828e916dddf4abd))

- **agents**: Use a dedicated routing model ([#425](https://github.com/gioelemo/EngiAI/pull/425),
  [`9691b42`](https://github.com/gioelemo/EngiAI/commit/9691b42282d8682790cbb3e3f1ccf46a28000d79))

- **db**: Index messages by conversation ([#363](https://github.com/gioelemo/EngiAI/pull/363),
  [`2f88f46`](https://github.com/gioelemo/EngiAI/commit/2f88f468a545c2d633889fc106f692c13e590a9d))

- **ui**: Build one supervisor per session instead of one per chat
  ([#362](https://github.com/gioelemo/EngiAI/pull/362),
  [`89a7420`](https://github.com/gioelemo/EngiAI/commit/89a74206a4f42d6c6b3260416519aaa3b48a69ae))


## v1.1.0 (2025-12-15)


## v1.0.0 (2025-11-17)

### Features

- Migrate to external Prusa MCP server with HTTP/SSE transport
  ([`559f106`](https://github.com/gioelemo/EngiAI/commit/559f106431e7bb02aaf825c3ab50ba73b75c7c3e))


## v0.0.1 (2025-11-05)

- Initial Release
