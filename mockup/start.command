#!/bin/zsh
# Double-click to open the PolicyDiff mockup.
cd "${0:A:h}/site" && (sleep 1; open http://localhost:8791) & cd "${0:A:h}/site" && exec python3 -m http.server 8791 --bind 127.0.0.1
