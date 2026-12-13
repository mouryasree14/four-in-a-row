#!/bin/sh
# Downloads and builds the perfect solver (by Pascal Pons, AGPL-3.0; not bundled here)
set -e
git clone https://github.com/PascalPons/connect4 solver
make -C solver
curl -L -o solver/7x6.book https://github.com/PascalPons/connect4/releases/download/book/7x6.book
