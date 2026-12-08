#!/usr/bin/env bash
# One-shot publisher for the EgoMatch code repository (run this YOURSELF in Git Bash -- it needs your
# GitHub login once, which only you can type):
#   1. create an empty repo named EgoMatch on https://github.com/new  (no README, no license -- this
#      folder already has both), then
#   2. bash push_to_github.sh
# Git will ask for your username and a personal access token (or open the browser sign-in); after that
# the repository is public and this script prints the URL to cite in the paper.
set -euo pipefail
USER="liranyang123456-commits"
REPO="EgoMatch"
cd "$(dirname "$0")"
git remote remove origin 2>/dev/null || true
git remote add origin "https://github.com/${USER}/${REPO}.git"
git branch -M main
git push -u origin main
echo
echo "Published: https://github.com/${USER}/${REPO}"
echo "Cite in the paper as:  https://github.com/${USER}/${REPO}"
