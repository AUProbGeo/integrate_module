Forward Models
--------------

INTEGRATE can compute EM prior data with several forward models: GA-AEM,
anemone (on CPU or GPU) and SimPEG. These examples compare their accuracy
against AarhusInv (HGG Workbench), their run time, and their effect on the
posterior.

The accuracy tests use Workbench inversions with the AarhusInv response of
the inversion models: DAUGAARD for tTEM, and SKYTEM_REF (anonymized) for
airborne SkyTEM with a flight height that varies between soundings.
