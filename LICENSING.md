# Licensing

**In short:** use Korat for anything, paid work included, and what you make with it is yours to sell. Offering Korat itself to others as a service needs a separate license.

This page explains. What counts is the text of the licenses.

## Which part is under which license

| Part | License |
|---|---|
| The service (`backend/`), engine (`engine/`), and everything not named below | [Elastic License 2.0](LICENSE) |
| The desktop, browser and iOS clients (`app/`, `ios/`) | [GPL-3.0-or-later](app/LICENSE) |
| Plugin examples (`plugins/examples/`) | [GPL-3.0-or-later](app/LICENSE) |
| Official plugins (each submodule under `plugins/official/`) | [Apache-2.0](plugins/LICENSE-APACHE) |
| Plugin SDK (`plugins/sdk/`) | GPL-3.0-or-later OR Apache-2.0 |
| Shared plugin crates (`plugins/official/{onig,phones,planes,speech,tokens}`) | [Apache-2.0](plugins/LICENSE-APACHE) |
| Shared plugin host and management code (`plugins/host/`, `plugins/manager/`) | Elastic-2.0 OR GPL-3.0-or-later |
| Shared service sources (`backend/src/plugins/{brings,steps}.rs`, `backend/src/store/{catalogue,folder,get,index}.rs`) | Elastic-2.0 OR GPL-3.0-or-later |
| Shared node definitions (`backend/nodes/basic/`, `backend/nodes/api/`, `backend/nodes/words/en.json`) | Elastic-2.0 OR GPL-3.0-or-later |
| What others made | its own: [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md), [THIRD-PARTY-LICENSES.md](THIRD-PARTY-LICENSES.md) |

The remaining Korat code in `backend/` and `engine/` is under Elastic-2.0. The service imports speech and phoneme utilities from the shared plugin crates. The Apache license for those libraries does not extend to the service or engine. Third-party code and data keep their original terms. The plugin license does not cover model weights or grant trademark rights.

The app and the service are separate programs that talk over HTTP. No-engine workflows run in the client.

## What you may do

- Use Korat, change it and pass it on, for yourself or in a company, for paid work too.
- Do as you like with what you make: pictures, videos, sounds, texts. Korat claims nothing in them. Sell them, use them in products, make them for clients. The license of the model you used still holds.
- Run it on a server for the people of your own company or organisation.
- Run your own copy on a machine you rent.

## What needs a separate license

Giving others the use of the service or the engine as a hosted or managed service, whether they pay or not. For example:

- a website, an app or a bot in which others generate with Korat;
- an API for others that Korat answers;
- a cloud or a GPU host that offers Korat, ready to use, as part of what it sells.

## Separate licenses

The licensor is [catblob](https://github.com/catblob-hash), who can license Korat on other terms as well. Ask on the [Discord](https://discord.gg/2geCAahrgM). A separate license holds once it is agreed in writing.

What Korat contains of others' work stays under its own license in any case. That includes the parts of the app that come from ComfyUI, which are under the GPL.

## Earlier versions

The app up to 1.1.0 and the service up to 1.3.2 were released under GPL-3.0-or-later. Those releases stay under it.
