"""Headless version of the browser simulator.

Everything here runs without a browser or a screen, so training and
benchmarks can run in a terminal or in CI. The modules follow the files in
``src/core`` of the JavaScript simulator closely enough that the same seed
and the same brain give the same distance in both.
"""
