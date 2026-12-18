"""
Newton–Raphson solver for nonlinear junction problems in vascular networks using JAX.

This module provides the Newton–Raphson solver for the systems of nonlinear equations
that arise in vascular junction models (e.g., bifurcation, anastomosis, conjunction).
The Jacobian is re-evaluated at every update and the iteration stops on the norm of
the residual. Its derivative is taken from the converged equations (implicit function
theorem (``lax.custom_root``)), not through the iterations.

Main function
-------------
newton_raphson
    Junction solve: Newton–Raphson from the vessel-end state until the residual is below
    a tolerance, differentiated by the implicit function theorem.

Dependencies
------------
- jax.numpy (jnp): Array operations and linear algebra routines.
- jax.lax: while_loop for the iteration, custom_root for its derivative.
- jaxtyping.jaxtyped: Static type annotations for JAX arrays.
- beartype.beartype: Runtime type checking of function signatures.
- src.types: Domain-specific type aliases for state and Jacobian shapes.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jaxtyping import jaxtyped
from beartype import beartype as typechecker

from src.types import (
    HexaFloat,
    QuadFloat,
)


# Stopping rule of the junction solve: iterate while the 2-norm of the residual is above TOL,
# at most CAP updates.
TOL = 1e-5
CAP = 30


@jaxtyped(typechecker=typechecker)
def newton_raphson(
    fun_f: Callable,
    jacobian_fn: Callable,
    u0: QuadFloat | HexaFloat,
) -> QuadFloat | HexaFloat:
    """
    Solve the junction equations by the Newton–Raphson method, started at the vessel-end state.

    Each update solves J(u) · Δu = –f(u) with the Jacobian evaluated at the current
    iterate, while the 2-norm of f is above TOL and for at most CAP updates.

    Parameters
    ----------
    fun_f : Callable[[u], f]
        Residual function of the junction, f(u) with the same shape as u.
    jacobian_fn : Callable[[u], J]
        Jacobian matrix J = ∂f/∂u as a function of u, shape (m, m) with m = len(u0).
    u0 : QuadFloat or HexaFloat
        Vessel-end state [velocities, fourth roots of the areas], the start of the iteration.

    Returns
    -------
    QuadFloat or HexaFloat
        The converged junction state.
    """

    def iterate(f, u):
        def cond(state):
            _, fu, _, it = state
            return (jnp.linalg.norm(fu) > TOL) & (it < CAP)

        def body(state):
            u, fu, j, it = state
            u = u + jnp.linalg.solve(j, -fu)
            return u, f(u), jacobian_fn(u), it + 1

        return lax.while_loop(cond, body, (u, f(u), jacobian_fn(u), 0))[0]

    def tangent_solve(g, y):
        return jnp.linalg.solve(jax.jacfwd(g)(jnp.zeros_like(y)), y)

    return lax.custom_root(fun_f, u0, iterate, tangent_solve)
