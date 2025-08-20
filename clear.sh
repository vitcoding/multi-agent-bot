#!/usr/bin/env bash

find . | grep -E "__pycache__" | xargs rm -rf
# find . | grep -E ".venv" | xargs rm -rf

# find . | grep -E ".git" | xargs rm -rf



###
find . | grep -E ".langgraph_api" | xargs rm -rf