"""Parametric CAD: parts described as a spec of named dimensions and features.

A part is never code. The CAD agent writes a spec (``spec.PartSpec``): named
parameters, which may be derived from one another through a small arithmetic
language (``expressions``), and an ordered list of features (bodies, cuts,
holes, fillets). Our own builder turns that into geometry, so nothing a model
writes is ever executed, and every dimension is something a person can edit.

This package imports nothing heavy at module level: build123d pulls in
IPython, sklearn and more, and is imported inside the builder's functions.
"""
