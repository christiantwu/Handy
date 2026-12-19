# handy-keys, vendored for the fork

This is handy-keys 0.3.5 from crates.io (upstream: https://github.com/handy-computer/handy-keys),
patched in through `[patch.crates-io]` in `src-tauri/Cargo.toml`. The first fork commit that
touches this directory is the unchanged crate; later ones are the fork's changes.

## Change: stale modifiers are re-checked while held (Linux)

The Linux listener tracks held modifiers from the events it reads, and a hotkey matches only
when the modifiers are exactly its own. Upstream re-checks them against the kernel's key state
only when a device disappears or the kernel drops events, and that re-check also *adopts* any
modifier the kernel reports held, including on keyboards that keyd has grabbed. keyd re-emits
physical Super as Alt, so the adopted Super is never released, and F14 alone stops matching
until the next device removal.

Seen twice on the Zenbook Duo (2026-11-18 and 2026-12-18): dictation's F14 stopped working
right after a virtual input device went away. Reproduced on purpose: hold Super on a test
keyboard that keyd grabs, create and remove a second device, release Super, and F14 is ignored.

The fix (`src/platform/linux/listener.rs`): while any modifier is tracked, the poll loop
re-checks the modifiers every 250 ms and releases the ones no device still holds. The check
never adopts. See `STALE_MODIFIER_CHECK` and `release_stale_modifiers`.

## Updating

When Handy moves to a newer handy-keys, check whether upstream fixed this. If it did, drop the
patch line and this directory. If not, vendor the new version unchanged in one commit, then
re-apply the change and its tests in the next.
