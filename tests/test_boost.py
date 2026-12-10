# tests/test_boost.py
import numpy as np
import pytest
from dscorr import DeltaSigmaConfig, DeltaSigma


@pytest.fixture(scope="module")
def unclustered_input():
    # lenses, randoms and sources all uniform over the same patch, so the true boost is 1
    rng = np.random.default_rng(42)
    n_lens, n_src = 400, 20000
    sky = lambda n: (150.0 + rng.uniform(-1, 1, n), 2.0 + rng.uniform(-1, 1, n))
    lra, ldec = sky(n_lens)
    rra, rdec = sky(5 * n_lens)
    sra, sdec = sky(n_src)
    nz_z = np.linspace(0.0, 2.0, 201)

    # lens weights higher than random weights on purpose
    lenses = dict(lens_ra=lra, lens_dec=ldec, lens_z=rng.uniform(0.4, 0.6, n_lens),
                  lens_w=rng.uniform(1.0, 2.0, n_lens))
    randoms = dict(rand_ra=rra, rand_dec=rdec, rand_z=rng.uniform(0.4, 0.6, 5 * n_lens),
                   rand_w=rng.uniform(0.5, 1.0, 5 * n_lens))
    sources = dict(source_ra=sra, source_dec=sdec, source_e1=rng.normal(0, 0.2, n_src),
                   source_e2=rng.normal(0, 0.2, n_src), nz_z=nz_z,
                   source_nz=np.exp(-0.5 * ((nz_z - 1.0) / 0.2) ** 2))
    return lenses, randoms, sources


def run_boost(inputs, n_rand):
    lenses, randoms, sources = inputs
    rand = {k: v[:n_rand] for k, v in randoms.items()}
    config = DeltaSigmaConfig(var_method="shot", fbias_nsamples=100, min_r=0.5, max_r=10.0,
                              nbins_r=4, use_boost=True, use_random_sub=True)
    np.random.seed(1)
    corr = DeltaSigma(**lenses, **rand, **sources, config=config)
    corr.process()
    return corr.results


def test_boost_is_one(unclustered_input):
    for n_rand in [400, 2000]:
        boost = run_boost(unclustered_input, n_rand)["boost"]
        assert np.all(np.abs(boost - 1) < 0.05), boost


def test_boost_same_for_1x_and_5x_randoms(unclustered_input):
    b1 = run_boost(unclustered_input, 400)["boost"]
    b5 = run_boost(unclustered_input, 2000)["boost"]
    assert np.allclose(b1, b5, rtol=0.05), (b1, b5)


def test_dsigma_uses_boost(unclustered_input):
    res = run_boost(unclustered_input, 2000)
    assert np.allclose(res["dsigma"], res["dsigma_raw"] * res["boost"] - res["dsigma_rand"])
