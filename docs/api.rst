API Reference
=============

Resamplers
----------

.. autosummary::
   :toctree: generated

   healpix_resample.NearestResampler
   healpix_resample.BilinearResampler
   healpix_resample.GridBilinearResampler
   healpix_resample.BicubicResampler
   healpix_resample.CloughTocherResampler
   healpix_resample.LanczosResampler
   healpix_resample.PSFResampler
   healpix_resample.CellPointResampler
   healpix_resample.GroupByResampler
   healpix_resample.ConservativeResampler
   healpix_resample.OverlapConservativeResampler

Along-track data
----------------

:class:`~healpix_resample.ScanResampler` converts lines of samples (nadir
altimeters, cloud radars and lidars, ship and aircraft tracks) to the HEALPix
cells crossed by the track -- see the
:doc:`user-guide/regrid_to_healpix_scan` page.

.. autosummary::
   :toctree: generated

   healpix_resample.ScanResampler
   healpix_resample.ScanCategoricalResults
   healpix_resample.level_for_spacing
   healpix_resample.scan.noise_from_differences

Conservative remapping
----------------------

Three distinct notions of conservation are available and are *not*
interchangeable: :class:`~healpix_resample.ConservativeResampler` performs
area-weighted hard binning (each sample to its containing cell),
:class:`~healpix_resample.OverlapConservativeResampler` performs
first-order overlap-area remapping from a rectilinear lat/lon grid (each
source cell split across the HEALPix cells it intersects, the formulation
used by ESMF/xESMF), and :class:`~healpix_resample.PSFResampler` with
``conservative=True`` solves a PSF-aware inverse problem under a global
conservation constraint. See the
:doc:`user-guide/regrid_to_healpix_overlap_conservative` page for the
comparison table.

Mask-like / categorical data
-----------------------------

:class:`~healpix_resample.BitmaskResampler` and :class:`~healpix_resample.CategoricalResampler` wrap an
ordinary interpolating resampler (default :class:`~healpix_resample.BilinearResampler`) to resample
integer bitmasks and mutually-exclusive class labels respectively -- see the
:doc:`user-guide/regrid_to_healpix_mask` page.

.. autosummary::
   :toctree: generated

   healpix_resample.BitmaskResampler
   healpix_resample.CategoricalResampler
   healpix_resample.CategoricalResampleResults

Large-scale processing
----------------------

:func:`~healpix_resample.subset_for_parent_cell` restricts a resampler's
input samples *and* output cells to one coarse HEALPix parent cell, so a
global dataset can be processed one parent cell at a time without ever
constructing a resampler over the full input. See the
:doc:`user-guide/regrid_to_healpix_parent_cell_subsetting` page for the
workflow.

.. autosummary::
   :toctree: generated

   healpix_resample.subset_for_parent_cell

PSF solve-then-crop
~~~~~~~~~~~~~~~~~~~

For PSF inversion, retain the local solve halo and select output cells only
after the solve. Constructor ``out_cell_ids`` instead restricts the unknowns.
See the parent-cell guide for source-area preservation and halo validation.

.. automethod:: healpix_resample.PSFResampler.resample_subset

PSF tangent vectors
~~~~~~~~~~~~~~~~~~~

Winds, currents and sea-ice velocity given by their east and north components
are resampled as vectors, through their three Cartesian components, then
projected on the frame of each cell. See the PSF user guide.

.. automethod:: healpix_resample.PSFResampler.resample_vector

.. automethod:: healpix_resample.PSFResampler.resample_vector_subset

HEALPix to UTM
--------------

:class:`~healpix_resample.HealpixToUTM` resamples HEALPix cell data onto a
regular raster in a projected (UTM) CRS, by building a resampler on the
pixel centers of the target grid and applying its ``invert()``. The operator
is built from the geometry alone and reports the HEALPix cells it needs
(``cell_ids``), so that only those are read from the source dataset. Requires
the optional dependency ``pyproj``. See the :doc:`user-guide/healpix_to_utm` page.

.. autosummary::
   :toctree: generated

   healpix_resample.HealpixToUTM
   healpix_resample.UTMGrid
   healpix_resample.healpix_to_utm
   healpix_resample.utm_crs_from_lonlat

Base class
----------

:class:`~healpix_resample.knn.KNeighborsResampler` is the base class inherited by all resamplers above.
Use it directly only if you need to implement a custom weighting scheme via :meth:`~healpix_resample.knn.KNeighborsResampler.comp_matrix`.

.. autosummary::
   :toctree: generated

   healpix_resample.knn.KNeighborsResampler

Output
------

All resamplers return a :class:`~healpix_resample.base.ResampleResults` dataclass.

.. autosummary::
   :toctree: generated

   healpix_resample.base.ResampleResults
   healpix_resample.base.VectorResampleResults

Internals
---------

These functions are not part of the public API but are documented here for contributors.
:func:`~healpix_resample.knn.healpix_weighted_nearest` is called internally by all resamplers to build the sparse operators.
:func:`~healpix_resample.psf.conjugate_gradient` and :func:`~healpix_resample.psf.least_squares_cg` are used internally by :class:`~healpix_resample.PSFResampler`.
:func:`~healpix_resample.psf.bounded_least_squares_cg` is the bounded variant used by :class:`~healpix_resample.PSFResampler` when ``resample()`` is called with ``clip``.
:func:`~healpix_resample.base.estimate_pixel_area` is used by :class:`~healpix_resample.PSFResampler` to auto-estimate per-sample pixel area when ``area`` is not supplied.

.. autosummary::
   :toctree: generated

   healpix_resample.knn.healpix_weighted_nearest
   healpix_resample.psf.conjugate_gradient
   healpix_resample.psf.least_squares_cg
   healpix_resample.psf.bounded_least_squares_cg
   healpix_resample.base.estimate_pixel_area
