Forward Models
--------------

INTEGRATE can compute EM prior data with several forward models: GA-AEM,
anemone (on CPU or GPU) and SimPEG. These examples compare their accuracy
against AarhusInv (HGG Workbench), their run time, and their effect on the
posterior.

The accuracy tests use Workbench inversions with the AarhusInv response of
the inversion models: TTEM_REF (anonymized, one day of DAUGAARD) for tTEM,
SKYTEM_REF (anonymized) for airborne SkyTEM, and DIAMOND_REF (anonymized)
for the low-flying Diamond system, whose waveform comes from an SR2
system-response file. In SKYTEM_REF
and DIAMOND_REF the flight height varies between soundings.
