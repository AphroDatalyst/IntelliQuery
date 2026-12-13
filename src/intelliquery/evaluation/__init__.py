"""Offline evaluation of retrieval and answering, with minimum-score gates.

A dataset is a directory holding a small corpus (Markdown documents with page breaks),
a set of questions with the pages that answer them, and the minimum scores the pipeline
must reach. `intelliquery eval` indexes the corpus through the real chunking and
embedding code, asks every question, scores the results and fails when a gate is missed.
"""
