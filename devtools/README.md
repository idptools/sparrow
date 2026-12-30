# Development, testing, and deployment tools

This directory contains the files Continuous Integration (CI) uses to test sparrow, and the scripts that made some of the data sparrow ships.


## Manifest

### Continuous Integration

* `conda-envs/test_env.yaml`: the environment the tests run in.
* `ci-constraints-py312.txt`: the versions of sparrow's dependencies the linting and type-checking job is pinned to.
* `legacy-miniconda-setup/before_install.sh`: installs Miniconda for Travis-CI. The GitHub Actions workflow does not use it.

### Scripts

* `scripts/build_nardini_reference_data.py`: downloads the published GIN data - the per-species backgrounds and the cluster centroids - and writes the files sparrow uses.
* `scripts/build_corrected_gin_reference.py`: refits the published centroids to sparrow's own vectors, which makes the two sets of centroids sparrow ships.
* `scripts/published_gin_centroids.py`: reads the published centroids, for the other two.
* `scripts/compare_gin_centroids.py`: makes the tables and figure that compare the published and refit centroids (`docs/gin_centroids`).
* `scripts/create_conda_env.py`: makes a new conda environment from a YAML file, given a name and a version of Python.

## How to contribute changes
- Clone the repository if you have write access to the main repo, fork the repository if you are a collaborator.
- Make a new branch with `git checkout -b {your branch name}`
- Make changes and test your code
- Ensure that the test environment dependencies (`conda-envs`) line up with sparrow's own (`pyproject.toml`)
- Push the branch to the repo (either the main or your fork) with `git push -u origin {your branch name}`
  * Note that `origin` is the default name assigned to the remote, yours may be different
- Make a PR on GitHub with your changes
- We'll review the changes and get your code into the repo after lively discussion!


## Checklist for updates
- [ ] Make sure there is an/are issue(s) opened for your specific update
- [ ] Create the PR, referencing the issue
- [ ] Debug the PR as needed until tests pass
- [ ] Tag the final, debugged version 
   *  `git tag -a vX.Y.Z [latest pushed commit] && git push --follow-tags`
- [ ] Get the PR merged in
