# Register a Korat plugin

Open **Plugin Store → My plugins** in the Korat desktop app. Submit a public repository URL as the owner. The catalog reads project details automatically. No manual approval is required. A passing check confirms the package format and file integrity. It cannot establish that the software is safe to run.

GitHub, GitLab.com and Codeberg personal projects are peers. You can start with any one of them. Each registered repository runs its own checks and can publish a new version independently. A plugin does not need to keep the same hosts across releases.

## Account verification

Korat receives requests through [GitHub Issues](https://github.com/korat-org/Korat/issues). A GitHub account is required to submit a request, even when the plugin is hosted exclusively on GitLab or Codeberg. Korat opens verification issues on the other hosts when needed. Leave the issues open and unedited while the checks run.

Sign in to each relevant account with a short-lived personal access token. Check the selected host before pasting the token. The app sends the credential only to that host, keeps it in memory for this session and signs out when the store closes. Confirm the target before submitting. The verification issues and registration request are public. They contain no credentials.

| Host | Desktop permission for creating issues |
| --- | --- |
| [GitHub](https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/scopes-for-oauth-apps) | A classic token with `public_repo` for requests to the public Korat project. |
| [GitLab](https://docs.gitlab.com/user/profile/personal_access_tokens/) | `api` for creating verification issues. |
| [Codeberg](https://forgejo.org/docs/latest/user/authentication/token-scope/) | Public repositories only, `read:user` and `write:issue`. |

Some scopes grant broader write access. Enable public issues for repositories that need a verification issue. Organizations and groups cannot register as individual owners.

The catalog records numeric project and account IDs and checks them on later requests. Transferring or renaming a repository stops its automatic imports. To link another repository, include its full URL in any registered project's README or `plugin.json` array named `mirrors`, then submit the new repository as its owner. Official status is restricted to the ten pinned Korat projects. Only the pinned official account can authorize additional repositories for those projects.

To unlist or restore a plugin, sign in to every distinct owner account across all its registered repositories. Select the plugin in **My plugins**, choose **Unlist** or **Relist**, then confirm. A single login covers multiple repositories owned by that account on the same platform. Korat checks all identities again before accepting the change. Unlisting reserves the ID and retains published hashes. It leaves existing installations in place. Check [request runs](https://github.com/korat-org/Korat/actions/workflows/register-plugin.yml) for the result.

## README layout

Put the preview **first** in the default branch's `README.md`, before the title, badges and summary. Use a relative link to an image in the same repository. The filename is up to you. If you have no preview, start with the title.

```markdown
![Preview of Film Grain](art/film-grain.webp)

# Film Grain

Apply grain to a photograph.
```

Use Markdown, an HTML `<img>` or a `<picture>` with an `<img>` and a dark-mode `<source media="(prefers-color-scheme: dark)">`. Use a wide image, ideally 600 × 210 or larger. Korat accepts static PNG, JPEG, WebP and GIF images and self-contained SVG geometry. The catalog skips small icons, badges and external links. It reads images in document order, so an older README can still have its preview below the title.

## Repository checks

Install the review job in each repository once, before tagging a release. Run one of these commands from a Korat checkout. Change the path to your plugin repository.

```sh
python3 -IB scripts/repository_ci.py install github ../my-plugin
python3 -IB scripts/repository_ci.py install gitlab ../my-plugin
python3 -IB scripts/repository_ci.py install codeberg ../my-plugin
```

Commit the generated `.korat/` scripts and workflow file. If you already have a workflow at the target path, generate the files in an empty directory and merge the job into your existing configuration. The installer refuses to overwrite different files. The job uses Python 3.9+ and Node.js 22+. You can also check a local file with `python3 -IB .korat/registry_review.py path/to/plugin.wasm`.

| Host | Run the job after all release files are public |
| --- | --- |
| GitHub Actions | Publish a release or dispatch **Korat plugin review** on its tag. The workflow needs read access to contents and permission to write commit statuses. |
| GitLab CI/CD | Run the tag pipeline with the `korat-review` job after your release job. Keep the pipeline and its review artifact publicly readable. If needed, retry the job after uploading the files. |
| Codeberg Forgejo Actions | Enable Actions and configure a [runner](https://docs.codeberg.org/ci/). Change the runner label in the template to match yours. Run the job on the release tag with permission to publish commit statuses. Hosted runners have limited availability. |

Each job reads the release from its own host. It checks the Wasm structure, embedded ID, version, API, nodes, options and declared network access without executing the module. It produces a SHA-256 digest covering the host, project, tag, commit, version and sorted list of filenames, sizes and hashes. GitHub and Codeberg publish a commit status. GitLab publishes a [job artifact](https://docs.gitlab.com/api/job_artifacts/). The catalog checks the digest and the files independently before accepting a new source or version. A missing result blocks that import. Project owners control their own CI, so a green workflow alone does not establish trust.

## Release layout

Use a public `https://HOST/OWNER/PROJECT` repository. Publish a release tagged `v1.2.3` or `1.2.3`. Its single SDK-built Wasm file must declare the same numeric version and plugin ID in its `korat.plugin` section. The registry validates the WebAssembly and reads the metadata without instantiating it.

| Host | Where to publish the files |
| --- | --- |
| GitHub, Codeberg | Attach each file to the release. |
| GitLab | Provide a direct release asset link for each file at `/-/releases/TAG/downloads/FILE`. |

Each release may contain up to 12 files totaling 256 MiB. Use plain filenames with letters, digits, dots, hyphens, underscores or plus signs. Source archives generated by hosting providers are outside the package. Installers load only the Wasm file.

## What the store reads

- Keep English titles, the summary and the license in `plugin.json`. The file must identify the same plugin and version as the release. The catalog checks the default branch first for that version, then the release tag. It can also use the embedded manifest. The store combines topics from every registered repository. Each plugin counts once per tag, regardless of case or duplicate topics.
- The store extracts each version's node list from the verified module. Node labels come from the matching key in the project manifest. For a localized plugin, `words.en` supplies English titles. Missing English labels fall back to IDs. Search by title or workflow key such as `sample` or `qwen-tts.speak`.
- Korat uses the first available verified repository in GitHub, GitLab, Codeberg order for the plugin summary and English `README.md` excerpt. The selected download host does not change the description or artwork.
- For previews, Korat checks the README on GitHub, then GitLab, then Codeberg. If none has a usable image, Korat shows a repository card with the verified owner's avatar, repository name, host and available counts. A pending or unavailable asset leaves the preview space empty. The catalog preserves transparency in WebP and addresses previews and README excerpts by SHA-256.
- Record the license with each release. Selecting an older version displays that version's license.
- Download totals add the public Wasm asset counters for each version and repository. Counts include downloads made outside the app. Ancillary files and source archives are excluded. A missing counter stays unknown. A partial total includes only the sources reporting numbers.

## File integrity and availability

The first approved file set for a version fixes its filenames, byte lengths and SHA-256 hashes. Every other repository serving that version must match it exactly. Publish a new version to change any file. If one repository is down, the others can still serve existing versions and publish new ones.

Every six hours, the catalog checks up to 24 versions in rotation. A version is withdrawn after three conclusive failures at least five hours apart across all its registered hosts. A single healthy copy keeps it listed. Timeouts, rate limits and server errors do not count as conclusive failures. Other versions remain independent. If no usable version remains, the plugin is unlisted. Restore the original files and submit the repository again as its owner to recover a withdrawn version.

## Updates

The catalog refreshes every six hours. A new repository submission also runs the checks. Each run inspects up to 100 recent releases per project and imports up to eight new versions per project. Submissions are limited to five per GitHub account per hour. A submission has a three-minute network budget and a limit of 80 requests. A full refresh has a 15-minute network budget and a limit of 600 requests. Both are limited to 512 MiB of network data per run.

| Service request | Result |
| --- | --- |
| `GET /studio/plugins/index` | Catalog, versions, nodes and sources |
| `GET /studio/plugins/updates` | Installed versions and available upgrades |
| `POST /studio/plugins` with `{"do":"update","name":"grain","source":"codeberg"}` | Update one plugin and prefer Codeberg |
| `POST /studio/plugins` with `{"do":"update"}` | Start all available updates |
| `GET /studio/downloads` | Check task completion or failure |

Without `source`, the service tries GitHub, GitLab and Codeberg in that order, then the Korat CDN when available. If the preferred host fails or returns different bytes, the service retries another registered source of that version.

## Operating the catalog

GitHub Actions separates read-only registration, publication and optional R2 synchronization. The publication job copies only the catalog and verified content-addressed assets. It commits `plugins/registry-state.json`, `plugins/catalog.json`, `docs/plugins.json` and files in `docs/catalog/`. A separate job [requests a Pages build](https://docs.github.com/en/rest/pages/pages#request-a-github-pages-build) after publication. The raw catalog remains available while the build runs.

For the optional mirror, issue a dedicated [R2 Object Read & Write token](https://developers.cloudflare.com/r2/api/s3/tokens/) for the `korat-releases` bucket. Set GitHub Actions secrets `KORAT_CATALOG_R2_ACCOUNT_ID`, `KORAT_CATALOG_R2_ACCESS_KEY_ID` and `KORAT_CATALOG_R2_SECRET_ACCESS_KEY`. The last two values are the token's S3 credentials. Leave all three unset for GitHub-only publishing.

Local checks use Python 3.9+, Node.js 22+ and the packages in `scripts/registry-requirements.txt`. The automated tests use fixture repositories. The audit reads all registered sources and checks their files. The refresh command updates local catalog files. Use `--index FILE` before the command and set `KORAT_CATALOG_DIR` to try changes in a separate directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --only-binary=:all: -r scripts/registry-requirements.txt
python3 -IB scripts/test_registry.py
python3 -IB scripts/test_registry_review.py
python3 -IB scripts/test_registry_previews.py
python3 -IB scripts/test_repository_ci.py
python3 -IB scripts/registry.py audit picture-and-video-model-executor
python3 -IB scripts/registry.py refresh
```

## Official Korat plugins

The ten official executors use English names ending in `Model Executor` and lowercase hyphenated IDs. For example, the project `korat-org/korat-plugin-language-models` publishes **Language Model Executor** as `language-model-executor`. Official code is licensed under Apache-2.0. Community plugins keep their own IDs, titles and licenses.

Former official IDs stay reserved. Workflow keys such as `sample`, `text-gen`, `drama3.speak` and `qwen-tts.speak` stay unchanged. The `pictures` and `language` manifest fields keep their spelling.

## Catalog compatibility

The [active catalog](../plugins/catalog.json), its copy at `plugins/index.json` and the
[GitHub Pages catalog](https://korat-org.github.io/Korat/plugins.json) contain identical
metadata and file digests.
