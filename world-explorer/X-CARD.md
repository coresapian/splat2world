# X Player Card — explorer.coresapian.com

World Explorer takes part in the X Player Card rollout. A post that
links the share URL renders a playable card inside X: the poster image
with a play button, and the explorer itself in a 480 by 480 frame.

## URLs

- Share URL (post this): `https://explorer.coresapian.com/play`
- Embed URL (the player frame): `https://explorer.coresapian.com/embed`
- Poster: `https://explorer.coresapian.com/poster-x.jpg` (480 by 480 JPEG)

`play.html` in this directory is the share page. It carries the card
meta tags (`twitter:card` set to `player`, `twitter:player` set to the
embed URL, `twitter:image` set to the poster) plus matching Open Graph
tags. There is no `twitter:player:stream` tag: X plays the embed URL
directly. `poster-x.jpg` in this directory is a screenshot of the live
explorer with the bundled sample scene loaded.

## How serving works

The explorer is a static site. Three exact-match locations are added to
its server block:

- `location = /play` serves `play.html` from the site root.
- `location = /poster-x.jpg` serves `poster-x.jpg` from the site root,
  with a one-day cache.
- `location = /embed` serves the app `index.html` at that path and adds
  a Content Security Policy whose `frame-ancestors` allows only
  `https://x.com`, its subdomains, `https://twitter.com`, and its
  subdomains. Every other path keeps the site policy, which allows
  framing by the site itself only.

The app loads its sample scene through a relative fetch
(`sample/manifest.json`), so the embed path must stay a single path
segment with no trailing slash: from `/embed`, the relative fetch
resolves to `/sample/manifest.json`. Scene parameters also work on the
embed path, for example `/embed?scene=<folder>`.

## Verification

```bash
curl -s https://explorer.coresapian.com/play | grep -o 'twitter:player[^>]*'
curl -sI https://explorer.coresapian.com/poster-x.jpg | head -n 5
curl -sI https://explorer.coresapian.com/embed | grep -i 'content-security-policy\|x-frame'
```

Expected: the player meta tag points at the embed URL, the poster
answers 200 with an image content type, and the embed response carries
the X-only `frame-ancestors` policy.
