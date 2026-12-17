"""Exact coefficients of the client's iirj 1.7 for GlobalQuake's three Butterworth band-passes.

They were printed by the library itself (tools/gqjava/GQCoefficients.java, converted by
tools/gen_coefficients.py), so with them the detector is identical to the original server bit for
bit at these sample rates. Each entry maps (sample rate, (low edge, high edge)) to the cascade's
rows (b0, b1, b2, a1, a2), a0 normalised to 1 and the gain folded into the first row. Other
sample rates fall back to the analytic design in filters.py, which agrees to about 1e-16.
"""

from __future__ import annotations


COEFFICIENTS = {
    (20.0, (2.0, 5.0)): (
            (float.fromhex('0x1.95c638edac5b7p-5'), float.fromhex('0x1.95c638edac5b7p-4'), float.fromhex('0x1.95c638edac5b7p-5'), float.fromhex('-0x1.584cec34acbaap-4'), float.fromhex('0x1.2bfd9a6c2fe49p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.5c88f5acc4deap0'), float.fromhex('0x1.727ef3ffee8acp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.59a42025b4f29p-1'), float.fromhex('0x1.4cb7bfb4961afp-2')),
        ),
    (20.0, (0.4, 5.0)): (
            (float.fromhex('0x1.1881c17c19af5p-3'), float.fromhex('0x1.1881c17c19af5p-2'), float.fromhex('0x1.1881c17c19af5p-3'), float.fromhex('-0x1.2a1203dfcdadbp-5'), float.fromhex('0x1.837138e95cffdp-2')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.dfe3b111a826ep0'), float.fromhex('0x1.c7d2911fb1201p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.dfc9a61369e87p-1'), float.fromhex('0x1.01b2cf64b0bc2p-4')),
        ),
    (20.0, (0.01, 5.0)): (
            (float.fromhex('0x1.53ba22136df9p-3'), float.fromhex('0x1.53ba22136df9p-2'), float.fromhex('0x1.53ba22136df9p-3'), float.fromhex('-0x1.11a71d3cac449p-10'), float.fromhex('0x1.56686c68d8621p-2')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ff321ce8555a7p0'), float.fromhex('0x1.fe6584fba4e83p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.ff321cc732a8ep-1'), float.fromhex('0x1.9bc6719aae79fp-10')),
        ),
    (25.0, (2.0, 5.0)): (
            (float.fromhex('0x1.d529276fb1f07p-6'), float.fromhex('0x1.d529276fb1f07p-5'), float.fromhex('0x1.d529276fb1f07p-6'), float.fromhex('-0x1.27d74af473c1p-1'), float.fromhex('0x1.416c5f40c443p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.89b7d9c2949bap0'), float.fromhex('0x1.8fa3555873cf7p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.f6e7ece10f34bp-1'), float.fromhex('0x1.bb1fd6b0ac2c8p-2')),
        ),
    (25.0, (0.4, 5.0)): (
            (float.fromhex('0x1.4b3971c3f46d6p-4'), float.fromhex('0x1.4b3971c3f46d6p-3'), float.fromhex('0x1.4b3971c3f46d6p-4'), float.fromhex('-0x1.e2623143c1f4p-2'), float.fromhex('0x1.a1d39207df7d6p-2')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.e6d6c3b5ea2efp0'), float.fromhex('0x1.d2e8d3f47bdd9p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.2000907b3cbe5p0'), float.fromhex('0x1.aed5afbb20b51p-3')),
        ),
    (25.0, (0.01, 5.0)): (
            (float.fromhex('0x1.91adb48d19a0ep-4'), float.fromhex('0x1.91adb48d19a0ep-3'), float.fromhex('0x1.91adb48d19a0ep-4'), float.fromhex('-0x1.ae62f3463ba47p-2'), float.fromhex('0x1.6d42705bd7763p-2')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ff5b5e5295a9fp0'), float.fromhex('0x1.feb790b149e13p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.2855ab99a16ddp0'), float.fromhex('0x1.4702903a82b7p-3')),
        ),
    (31.25, (2.0, 5.0)): (
            (float.fromhex('0x1.0b36ae152661bp-6'), float.fromhex('0x1.0b36ae152661bp-5'), float.fromhex('0x1.0b36ae152661bp-6'), float.fromhex('-0x1.ea33941a77747p-1'), float.fromhex('0x1.5a92774b3e05fp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.aa020c588dd1bp0'), float.fromhex('0x1.a61fa15fae3c6p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.37d22a32e932ep0'), float.fromhex('0x1.0d08b68bbd67fp-1')),
        ),
    (31.25, (0.4, 5.0)): (
            (float.fromhex('0x1.83a3093730f02p-5'), float.fromhex('0x1.83a3093730f02p-4'), float.fromhex('0x1.83a3093730f02p-5'), float.fromhex('-0x1.a0b62399e973ap-1'), float.fromhex('0x1.d912f9148e343p-2')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ec33099eeb046p0'), float.fromhex('0x1.dbc97b25b618fp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.46e36cea2d0f2p0'), float.fromhex('0x1.56b48182753ap-2')),
        ),
    (31.25, (0.01, 5.0)): (
            (float.fromhex('0x1.d7f519a77f36cp-5'), float.fromhex('0x1.d7f519a77f36cp-4'), float.fromhex('0x1.d7f519a77f36cp-5'), float.fromhex('-0x1.82a62e1077b58p-1'), float.fromhex('0x1.a17144186d538p-2')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ff7c57535a2bcp0'), float.fromhex('0x1.fef93668ab734p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.4a49ebb872092p0'), float.fromhex('0x1.2a9dbc5c5bf6p-2')),
        ),
    (40.0, (2.0, 5.0)): (
            (float.fromhex('0x1.19c301c3c0da7p-7'), float.fromhex('0x1.19c301c3c0da7p-6'), float.fromhex('0x1.19c301c3c0da7p-7'), float.fromhex('-0x1.43f0f45f53b3cp0'), float.fromhex('0x1.76109aaa9b87p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.c308a28e252bdp0'), float.fromhex('0x1.b980697a042bp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.6a09e667f3bcdp0'), float.fromhex('0x1.39c106600c4e1p-1')),
        ),
    (40.0, (0.4, 5.0)): (
            (float.fromhex('0x1.a5e50df0dd29bp-6'), float.fromhex('0x1.a5e50df0dd29bp-5'), float.fromhex('0x1.a5e50df0dd29bp-6'), float.fromhex('-0x1.1b4c2b09ac141p0'), float.fromhex('0x1.10ad858a3affbp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.f0bfb35eaeb74p0'), float.fromhex('0x1.e39606a46d30ep-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.6a09e667f3bcep0'), float.fromhex('0x1.ce5a8df52542ap-2')),
        ),
    (40.0, (0.01, 5.0)): (
            (float.fromhex('0x1.0250abd34a8f8p-5'), float.fromhex('0x1.0250abd34a8f8p-4'), float.fromhex('0x1.0250abd34a8f8p-5'), float.fromhex('-0x1.0be59f835377ap0'), float.fromhex('0x1.ea71bf614eb15p-2')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ff992bd5fafacp0'), float.fromhex('0x1.ff32aa8e2c234p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.6a09e667f3bcdp0'), float.fromhex('0x1.a918e408702acp-2')),
        ),
    (50.0, (2.0, 5.0)): (
            (float.fromhex('0x1.37548f8c4c42p-8'), float.fromhex('0x1.37548f8c4c42p-7'), float.fromhex('0x1.37548f8c4c42p-8'), float.fromhex('-0x1.770f8714f0b57p0'), float.fromhex('0x1.8cc07728c06ebp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.d2e7a9d2f5e7ap0'), float.fromhex('0x1.c74e5c3a67a4ap-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.8c121996608ebp0'), float.fromhex('0x1.5bf47070848d8p-1')),
        ),
    (50.0, (0.4, 5.0)): (
            (float.fromhex('0x1.df3330f4c9227p-7'), float.fromhex('0x1.df3330f4c9227p-6'), float.fromhex('0x1.df3330f4c9227p-7'), float.fromhex('-0x1.4f209a19558dbp0'), float.fromhex('0x1.31e7aa0ff53b9p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.f3eba2b308d06p0'), float.fromhex('0x1.e92fb7f6c814ep-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.84414e2f5c2a2p0'), float.fromhex('0x1.154cab127307ep-1')),
        ),
    (50.0, (0.01, 5.0)): (
            (float.fromhex('0x1.2706b67a6ada2p-6'), float.fromhex('0x1.2706b67a6ada2p-5'), float.fromhex('0x1.2706b67a6ada2p-6'), float.fromhex('-0x1.408819302b837p0'), float.fromhex('0x1.1812935bc6284p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ffadc0cc687bap0'), float.fromhex('0x1.ff5bb6a71b6e3p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.827bbd0413e9cp0'), float.fromhex('0x1.054849e1a5d24p-1')),
        ),
    (62.5, (2.0, 5.0)): (
            (float.fromhex('0x1.53b9454ae33e1p-9'), float.fromhex('0x1.53b9454ae33e1p-8'), float.fromhex('0x1.53b9454ae33e1p-9'), float.fromhex('-0x1.9bfe5589a8e97p0'), float.fromhex('0x1.a0b3b2218a0a9p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.de55233fa334fp0'), float.fromhex('0x1.d263f05b957bfp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.a605bb6529fc5p0'), float.fromhex('0x1.78ed70f3a7723p-1')),
        ),
    (62.5, (0.4, 5.0)): (
            (float.fromhex('0x1.0c21abe10a919p-7'), float.fromhex('0x1.0c21abe10a919p-6'), float.fromhex('0x1.0c21abe10a919p-7'), float.fromhex('-0x1.7721058fba06p0'), float.fromhex('0x1.514d233e82d83p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.f66990bbdad03p0'), float.fromhex('0x1.edb0b761db7aap-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.9a2c26f86e4f4p0'), float.fromhex('0x1.3cdc24644ff2bp-1')),
        ),
    (62.5, (0.01, 5.0)): (
            (float.fromhex('0x1.4bec5b824c954p-7'), float.fromhex('0x1.4bec5b824c954p-6'), float.fromhex('0x1.4bec5b824c954p-7'), float.fromhex('-0x1.69ef0b6d83fbp0'), float.fromhex('0x1.39d4ac112d146p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ffbe3660df6dap0'), float.fromhex('0x1.ff7c8eb7b5428p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.97776e481e943p0'), float.fromhex('0x1.2f24b7db5492dp-1')),
        ),
    (80.0, (2.0, 5.0)): (
            (float.fromhex('0x1.573658f1befcdp-10'), float.fromhex('0x1.573658f1befcdp-9'), float.fromhex('0x1.573658f1befcdp-10'), float.fromhex('-0x1.b8eae4b3dd2d9p0'), float.fromhex('0x1.b37473d57c1ddp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.e75f580c6148ep0'), float.fromhex('0x1.dc27b81921548p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.bbb37dc1819e5p0'), float.fromhex('0x1.93a0d5499390ep-1')),
        ),
    (80.0, (0.4, 5.0)): (
            (float.fromhex('0x1.159c1fc202693p-8'), float.fromhex('0x1.159c1fc202693p-7'), float.fromhex('0x1.159c1fc202693p-8'), float.fromhex('-0x1.98ba112d2bea7p0'), float.fromhex('0x1.7087be51cbacap-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.f88f832c3f5cfp0'), float.fromhex('0x1.f1a6dd5fb214ap-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.ae3c3c12a1f56p0'), float.fromhex('0x1.61dd6f198bb4bp-1')),
        ),
    (80.0, (0.01, 5.0)): (
            (float.fromhex('0x1.59829b11f6475p-8'), float.fromhex('0x1.59829b11f6475p-7'), float.fromhex('0x1.59829b11f6475p-8'), float.fromhex('-0x1.8d5cb8abbcd21p0'), float.fromhex('0x1.5c11d70b75ecep-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ffcc9c293c679p0'), float.fromhex('0x1.ff994d0d83be5p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.ab21e837c55bap0'), float.fromhex('0x1.5665fb6a4a206p-1')),
        ),
    (100.0, (2.0, 5.0)): (
            (float.fromhex('0x1.6ea91eff93f1cp-11'), float.fromhex('0x1.6ea91eff93f1cp-10'), float.fromhex('0x1.6ea91eff93f1cp-11'), float.fromhex('-0x1.cb6730649710fp0'), float.fromhex('0x1.c194ecaa0e513p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ed446e5b0e383p0'), float.fromhex('0x1.e32f4b9a948d9p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.ca8d0d862f05ep0'), float.fromhex('0x1.a7903041b33b5p-1')),
        ),
    (100.0, (0.4, 5.0)): (
            (float.fromhex('0x1.2e427cafa2dd4p-9'), float.fromhex('0x1.2e427cafa2dd4p-8'), float.fromhex('0x1.2e427cafa2dd4p-9'), float.fromhex('-0x1.afbb06a78ef02p0'), float.fromhex('0x1.891b24eb68cd3p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.fa13bc5b62a9fp0'), float.fromhex('0x1.f47ead1f9b7e6p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.bd2e09d88c924p0'), float.fromhex('0x1.7de93fae8b827p-1')),
        ),
    (100.0, (0.01, 5.0)): (
            (float.fromhex('0x1.79ccd6850ad9dp-9'), float.fromhex('0x1.79ccd6850ad9dp-8'), float.fromhex('0x1.79ccd6850ad9dp-9'), float.fromhex('-0x1.a609475a72162p0'), float.fromhex('0x1.776c285b47d83p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ffd6e442e6adap0'), float.fromhex('0x1.ffadd5ca9b62fp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.ba12e4697b126p0'), float.fromhex('0x1.743c4f68c15e5p-1')),
        ),
    (125.0, (2.0, 5.0)): (
            (float.fromhex('0x1.84b08f843904fp-12'), float.fromhex('0x1.84b08f843904fp-11'), float.fromhex('0x1.84b08f843904fp-12'), float.fromhex('-0x1.d8c580bd3a7acp0'), float.fromhex('0x1.cd511c39ba4b1p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.f1a3c48794c01p0'), float.fromhex('0x1.e8d98649162ep-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.d606d72acaba3p0'), float.fromhex('0x1.b81420a1af685p-1')),
        ),
    (125.0, (0.4, 5.0)): (
            (float.fromhex('0x1.459ece13a94f7p-10'), float.fromhex('0x1.459ece13a94f7p-9'), float.fromhex('0x1.459ece13a94f7p-10'), float.fromhex('-0x1.c16d37e84143p0'), float.fromhex('0x1.9e3076e41719fp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.fb479d5eae0d8p0'), float.fromhex('0x1.f6c72cec26e1fp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.c990988e92743p0'), float.fromhex('0x1.957505f0f8a74p-1')),
        ),
    (125.0, (0.01, 5.0)): (
            (float.fromhex('0x1.9880ea395fb1fp-10'), float.fromhex('0x1.9880ea395fb1fp-9'), float.fromhex('0x1.9880ea395fb1fp-10'), float.fromhex('-0x1.b94a44c811361p0'), float.fromhex('0x1.8f2663565590dp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ffdf1d97dfd5bp0'), float.fromhex('0x1.ffbe43adda568p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.c6a5ed855f186p0'), float.fromhex('0x1.8d5aa33c5cbeap-1')),
        ),
    (150.0, (2.0, 5.0)): (
            (float.fromhex('0x1.cc8c2fd8c5928p-13'), float.fromhex('0x1.cc8c2fd8c5928p-12'), float.fromhex('0x1.cc8c2fd8c5928p-13'), float.fromhex('-0x1.e0f0cb143b5a8p0'), float.fromhex('0x1.d55a1866547efp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.f46209512a83p0'), float.fromhex('0x1.eca65cb1da92p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.dd781591672f5p0'), float.fromhex('0x1.c363831b7dabdp-1')),
        ),
    (150.0, (0.4, 5.0)): (
            (float.fromhex('0x1.8629e43386e2ep-11'), float.fromhex('0x1.8629e43386e2ep-10'), float.fromhex('0x1.8629e43386e2ep-11'), float.fromhex('-0x1.ccd461fdc48b8p0'), float.fromhex('0x1.acf82f7e7f3fep-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.fc138e515c71p0'), float.fromhex('0x1.f84e06715f9a9p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.d20eff5d45937p0'), float.fromhex('0x1.a5c299038d336p-1')),
        ),
    (150.0, (0.01, 5.0)): (
            (float.fromhex('0x1.eabfd605e8ad9p-11'), float.fromhex('0x1.eabfd605e8ad9p-10'), float.fromhex('0x1.eabfd605e8ad9p-11'), float.fromhex('-0x1.c5d7452b498bap0'), float.fromhex('0x1.9feb59902c17bp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ffe498fafdd29p0'), float.fromhex('0x1.ffc937dbd8719p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.cf5f83a07d5bdp0'), float.fromhex('0x1.9ec9793d69437p-1')),
        ),
    (200.0, (2.0, 5.0)): (
            (float.fromhex('0x1.90509cf2f1a82p-14'), float.fromhex('0x1.90509cf2f1a82p-13'), float.fromhex('0x1.90509cf2f1a82p-14'), float.fromhex('-0x1.ea467768c4acep0'), float.fromhex('0x1.dfa1941e2818p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.f79df0313df94p0'), float.fromhex('0x1.f16df87bcfee6p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.e687898b4b548p0'), float.fromhex('0x1.d1e257e9bf004p-1')),
        ),
    (200.0, (0.4, 5.0)): (
            (float.fromhex('0x1.581a16c802527p-12'), float.fromhex('0x1.581a16c802527p-11'), float.fromhex('0x1.581a16c802527p-12'), float.fromhex('-0x1.da9755771b67bp0'), float.fromhex('0x1.c047e79a00848p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.fd110760ef962p0'), float.fromhex('0x1.fa37fd5218944p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.dcf83512048f6p0'), float.fromhex('0x1.bae20ee24a882p-1')),
        ),
    (200.0, (0.01, 5.0)): (
            (float.fromhex('0x1.b24a7b7a7eb27p-12'), float.fromhex('0x1.b24a7b7a7eb27p-11'), float.fromhex('0x1.b24a7b7a7eb27p-12'), float.fromhex('-0x1.d528919db1b4p0'), float.fromhex('0x1.b5fd65bb9abedp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ffeb7307c851dp0'), float.fromhex('0x1.ffd6e960e8e35p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.dab3d54827026p0'), float.fromhex('0x1.b56dacf81b454p-1')),
        ),
    (250.0, (2.0, 5.0)): (
            (float.fromhex('0x1.a165479916382p-15'), float.fromhex('0x1.a165479916382p-14'), float.fromhex('0x1.a165479916382p-15'), float.fromhex('-0x1.ef641e7a428cdp0'), float.fromhex('0x1.e5ec40449a1dp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.f973d9f079e5cp0'), float.fromhex('0x1.f45083a657e75p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.ebd525c540f04p0'), float.fromhex('0x1.dac815749de72p-1')),
        ),
    (250.0, (0.4, 5.0)): (
            (float.fromhex('0x1.6a08753985e5p-13'), float.fromhex('0x1.6a08753985e5p-12'), float.fromhex('0x1.6a08753985e5p-13'), float.fromhex('-0x1.e29025771816ep0'), float.fromhex('0x1.cc5288d82a1b6p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.fda858cb01478p0'), float.fromhex('0x1.fb5ebf1dc2827p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.e3af7c9c171f8p0'), float.fromhex('0x1.c7fba86e11cb7p-1')),
        ),
    (250.0, (0.01, 5.0)): (
            (float.fromhex('0x1.c9e5dcf8e89cdp-13'), float.fromhex('0x1.c9e5dcf8e89cdp-12'), float.fromhex('0x1.c9e5dcf8e89cdp-13'), float.fromhex('-0x1.de209ebc873c9p0'), float.fromhex('0x1.c3d708f378aa7p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ffef8f5d35bdcp0'), float.fromhex('0x1.ffdf20da04b09p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.e1be71b4a9ed9p0'), float.fromhex('0x1.c380c9d99d1b2p-1')),
        ),
    (500.0, (2.0, 5.0)): (
            (float.fromhex('0x1.b0f9ec8d6825cp-18'), float.fromhex('0x1.b0f9ec8d6825cp-17'), float.fromhex('0x1.b0f9ec8d6825cp-18'), float.fromhex('-0x1.f87c667f5dfc7p0'), float.fromhex('0x1.f2c80b501f685p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.fce2d2ffd6788p0'), float.fromhex('0x1.fa20623a6610bp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.f621343b9d233p0'), float.fromhex('0x1.ed0d8e6625c04p-1')),
        ),
    (500.0, (0.4, 5.0)): (
            (float.fromhex('0x1.7ea344ef77632p-16'), float.fromhex('0x1.7ea344ef77632p-15'), float.fromhex('0x1.7ea344ef77632p-16'), float.fromhex('-0x1.f1cd39bccaed4p0'), float.fromhex('0x1.e57345b3a5d6cp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.fed5492b76f92p0'), float.fromhex('0x1.fdae17cf1edbfp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.f188f860cbb1cp0'), float.fromhex('0x1.e33a2efdc3ac2p-1')),
        ),
    (500.0, (0.01, 5.0)): (
            (float.fromhex('0x1.e620cbf670331p-16'), float.fromhex('0x1.e620cbf670331p-15'), float.fromhex('0x1.e620cbf670331p-16'), float.fromhex('-0x1.ef7f5e0da19dp0'), float.fromhex('0x1.e0f355d97be0bp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.fff7c7d1daeecp0'), float.fromhex('0x1.ffef902b9e6a9p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.f06da5dc764ccp0'), float.fromhex('0x1.e0dc4caf5bb2ep-1')),
        ),
    (1000.0, (2.0, 5.0)): (
            (float.fromhex('0x1.b9192ee6c0b2ap-21'), float.fromhex('0x1.b9192ee6c0b2ap-20'), float.fromhex('0x1.b9192ee6c0b2ap-21'), float.fromhex('-0x1.fc7207e01e706p0'), float.fromhex('0x1.f958a58c7742ap-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.fe7baf32f688bp0'), float.fromhex('0x1.fd0e1e645b548p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.fb1e8aea8e4dfp0'), float.fromhex('0x1.f67058dcc4b27p-1')),
        ),
    (1000.0, (0.4, 5.0)): (
            (float.fromhex('0x1.899d4a932afap-19'), float.fromhex('0x1.899d4a932afap-18'), float.fromhex('0x1.899d4a932afap-19'), float.fromhex('-0x1.f909eba463822p0'), float.fromhex('0x1.f28b9eed9f1c7p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.ff6aeb09112c6p0'), float.fromhex('0x1.fed6b7b2653bdp-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.f8af96fa27882p0'), float.fromhex('0x1.f16961ba15f03p-1')),
        ),
    (1000.0, (0.01, 5.0)): (
            (float.fromhex('0x1.f53ef3cb47f06p-19'), float.fromhex('0x1.f53ef3cb47f06p-18'), float.fromhex('0x1.f53ef3cb47f06p-19'), float.fromhex('-0x1.f7ddb6a9ea742p0'), float.fromhex('0x1.f03a88b095934p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x1.0p1'), float.fromhex('0x1.0p0'), float.fromhex('-0x1.fffbe3f19b571p0'), float.fromhex('0x1.fff7c80531185p-1')),
            (float.fromhex('0x1.0p0'), float.fromhex('-0x0.0p0'), float.fromhex('-0x1.0p0'), float.fromhex('-0x1.f818aad70e87ap0'), float.fromhex('0x1.f03196e59a1f6p-1')),
        ),
}
