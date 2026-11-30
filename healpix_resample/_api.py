"""Resolve optional descriptive keywords without changing historical defaults."""
from functools import wraps
from inspect import signature

_MISSING = object()


def _provided(function, args, kwargs):
    params = signature(function).parameters
    known = {k: v for k, v in kwargs.items() if k in params}
    return {**signature(function).bind_partial(*args, **known).arguments, **kwargs}


def _set_compatible(kwargs, provided, name, value):
    previous = provided.get(name, _MISSING)
    if previous is not _MISSING:
        if previous != value:
            raise ValueError(f"Conflicting values for {name}: {previous!r} and {value!r}")
    else:
        kwargs[name] = value


def _grid_parameters(grid):
    from healpix_geo.auto import Grid

    if isinstance(grid, dict):
        grid = Grid(**grid)
    if not isinstance(grid, Grid) or grid.level is None:
        raise ValueError("grid must be a fixed-level healpix_geo.auto.Grid or its configuration")
    if grid.indexing_scheme not in ("nested", "ring"):
        raise ValueError("grid must use nested or ring indexing")
    ellipsoid = grid.ellipsoid
    if isinstance(ellipsoid, str):
        from healpix_geo.ellipsoid import resolve
        ellipsoid = resolve(ellipsoid)
    if "radius" in ellipsoid:
        return dict(level=grid.level, nest=grid.indexing_scheme == "nested",
                    ellipsoid="sphere", radius=ellipsoid["radius"])
    if ellipsoid.get("name") != "WGS84":
        raise ValueError("grid currently supports sphere and named WGS84 ellipsoids")
    return dict(level=grid.level, nest=grid.indexing_scheme == "nested", ellipsoid="WGS84")


def constructor_aliases(function):
    """Accept grid, n_neighbors, min_weight and sigma where the constructor supports them."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        provided = _provided(function, args, kwargs)
        for alias, historical in (("n_neighbors", "Npt"), ("min_weight", "threshold"),
                                  ("sigma", "sigma_m")):
            if alias in kwargs:
                value = kwargs.pop(alias)
                _set_compatible(kwargs, provided, historical, value)
        if "grid" in kwargs:
            grid = kwargs.pop("grid")
            for name, value in _grid_parameters(grid).items():
                _set_compatible(kwargs, provided, name, value)
        return function(*args, **kwargs)
    return wrapped


def damping_alias(function):
    """Accept damping as an alias for lam, preserving omitted-versus-explicit values."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        if "damping" in kwargs:
            provided = _provided(function, args, kwargs)
            _set_compatible(kwargs, provided, "lam", kwargs.pop("damping"))
        return function(*args, **kwargs)
    return wrapped
