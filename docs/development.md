[PolicyDiff](../README.md) / [Guides](../README.md#guides)

# Development

The Python package includes the compiled frontend. To rebuild after editing the React source, run `npm ci` and `npm run build` in `frontend/`, then rebuild the wheel. Include the generated JS, CSS and license notices with source changes.

Run `python -m unittest discover -s tests -v` from the repository root. Tests for optional integrations skip when their dependencies are absent.

Browser tests require Playwright and Chromium. Run these after installing the package.

```bash
python tests/browser/test_compare_browser.py
python tests/browser/test_report_browser.py
python tests/browser/test_sync_browser.py
```

With the default demo running on port 8765, run `python tests/browser/test_browser.py` and `python tests/browser/test_mesh_browser.py`.

Build a wheel with `python -m pip wheel . --no-deps -w dist`.

## Bundled Hopper recordings

The bundled data was generated with Gymnasium 1.2.2, NumPy 2.5.5 and MuJoCo 3.3.7. The evaluate command downloads the two public archives in [SOURCES.md](SOURCES.md) unless sac.zip and td3.zip exist locally. It verifies their hashes and reads specific raw actor tensors into NumPy. Each actor uses two ReLU layers and a tanh output. SAC uses the deterministic mean. No pickle is executed by this command.

- Public Hopper-v3 policies were evaluated in Gymnasium Hopper-v4 with default reset noise, dt 0.008 s and 1,000-step horizon. The six seeds are illustrative. These results are specific to the simulator version and inference implementation. Floating-point differences can change trajectories.
- Each Hopper frame contains 6 qpos, 6 qvel, 3 executed actions, 3 alternate predictions on this observation, 16 coordinates (two x,z endpoints each for torso, thigh, shin and foot), and transition reward. A null alternate prediction disables same-input mode on A. Episode score is the undiscounted sum of rewards.
