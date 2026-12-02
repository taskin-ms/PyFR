import json
import math

import numpy as np

from pyfr.cache import memoize
from pyfr.mpiutil import get_comm_rank_root, mpi
from pyfr.plugins.common import init_csv
from pyfr.plugins.solver.base import BaseSolverPlugin
from pyfr.quadrules import get_quadrule


class OUForcing:
   
    # Config keys 
    KEYS = {'velocity': '1.0', 'k_driv': '2.0', 'k_min': '1.0',
            'k_max': '3.0', 'st_spectform': '1', 'st_solweight': '0.5',
            'st_energy_coeff': '5.0e-3', 'st_seed': '140281',
            'end_time': '10.0', 'nsteps_per_turnover_time': '10'}

    # Park-Miller "minimal standard" generator, x <- 16807 x mod (2^31 - 1)
    PM_A, PM_M = 16807, 2147483647

    def __init__(self, inp, L):
        self.inp = inp
        p = {k: float(v) for k, v in inp.items()}
        if p['st_spectform'] not in {0, 1}:
            raise ValueError('federrath: st_spectform must be 0 or 1')
        self.seed_init = int(inp['st_seed'])
        if not 0 < self.seed_init < self.PM_M:
            raise ValueError(f'federrath: st_seed must be in [1, {self.PM_M})')

      
        twopi = 2*math.pi
        v = p['velocity']
        kmin, kmax = p['k_min']*twopi/L, p['k_max']*twopi/L
        self.tau = tau = L/p['k_driv']/v
        energy = p['st_energy_coeff']*(v*v*v)/L

       
        end_time = p['end_time']*tau
        nsteps = p['nsteps_per_turnover_time']*math.floor(end_time/tau + 0.5)
        self.dt = end_time/nsteps

       
        self.sigma = math.sqrt(energy/tau)
        self.zeta = z = p['st_solweight']
        self.swn = math.sqrt(3.0)/math.sqrt(1.0 - 2.0*z + 3.0*(z*z))

       
        m = int(p['k_max']) + 2
        npos = np.indices((m, m, m)).reshape(3, -1).T
        kpos = twopi*npos/L
        k = np.sqrt((kpos*kpos).sum(axis=1))
        band = (kmin <= k) & (k <= kmax)
        signs = np.array([[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]])
        self.modes = (npos[band, None]*signs).reshape(-1, 3)
        self.kvec = (kpos[band, None]*signs).reshape(-1, 3)
        k = k[band]

      
        kc, shape = kmin, 1.0
        if p['st_spectform'] == 1:
            kc = 0.5*(kmin + kmax)
            parab = -4.0/((kmax - kmin)*(kmax - kmin))
            shape = np.abs(parab*(k - kc)**2 + 1.0)
        self.ampl = np.repeat(np.sqrt(shape)*(kc/k), 4)
        self.scale = 2.0*self.swn*self.ampl
        self.fingerprint = {'inp': inp, 'nmodes': len(self.modes)}
        self._cache = {}

    def gauss(self, n):
     
        u = []
        for _ in range(2*n):
            self.seed = self.PM_A*self.seed % self.PM_M
            u.append(min((1.0/self.PM_M)*self.seed, 1.0 - 1.2e-7))
        return np.array([math.sqrt(2.0*math.log(1.0/u1))*math.cos(2*math.pi*u2)
                         for u1, u2 in zip(u[::2], u[1::2])])

    def fhat(self, ou):
   
        k, z = self.kvec, self.zeta
        kk = k[:, 0]*k[:, 0] + k[:, 1]*k[:, 1] + k[:, 2]*k[:, 2]
        ab = []
        for x in np.moveaxis(np.reshape(ou, (-1, 3, 2)), -1, 0):
            kx = k[:, 0]*x[:, 0] + k[:, 1]*x[:, 1] + k[:, 2]*x[:, 2]
            lng = k*kx[:, None]/kk[:, None]
            ab.append(z*(x - lng) + (1.0 - z)*lng)

        return self.scale[:, None]*(ab[0] + 1j*ab[1])

    def record(self, n):
        if not self._cache or n < min(self._cache):
            self.seed = self.seed_init
            ou = self.sigma*self.gauss(6*len(self.kvec))
            self._cache = {-1: (None, self.seed, ou)}

        # Exact OU step over dt from the previous record
        f = math.exp(-self.dt/self.tau)
        c = self.sigma*math.sqrt(1.0 - f*f)
        for i in range(max(self._cache) + 1, n + 1):
            _, self.seed, ou = self._cache[i - 1]
            ou = ou*f + c*self.gauss(len(ou))
            self._cache[i] = (self.fhat(ou), self.seed, ou)

        return self._cache[n]

    def window(self, n0, nrow):
       
        nm = len(self.modes)
        buf = np.zeros((nrow, 12*nm))
        for j in range(nrow):
            a = self.record(n0 + j)[0]
            buf[j, :6*nm] = np.stack([a.real, a.imag], axis=-1).ravel()
        self._cache = {n: v for n, v in self._cache.items() if n >= n0}

        return buf

    def state(self, n):
       
        _, seed, ou = self.record(n)
        return {'record': n, 'seed': seed,
                'ou': [float(x).hex() for x in ou], **self.fingerprint}

    def restore(self, doc):
       
        doc = doc | {'inp': {k: doc['inp'].get(k) for k in self.inp}}
        for k, v in self.fingerprint.items():
            if doc.get(k) != v:
                raise RuntimeError(f'federrath: {k} changed across restart; '
                                   'the stochastic sequence would not continue')
        ou = np.array([float.fromhex(h) for h in doc['ou']])
        self._cache = {doc['record']: (self.fhat(ou), doc['seed'], ou)}








class EnergySink:

    def __init__(self, intg, tplargs, extrns):
        self.backend = backend = intg.backend
        self._ele_banks = intg.system.ele_banks
        self._extrns = extrns

        backend.pointwise.register(
            'pyfr.plugins.solver.kernels.hitforcingwork'
        )

        # The macro is rendered with the work term but not the sink so that
        # it forms rho*u.f exactly as the source kernel does
        efrst = next(iter(intg.system.ele_map.values()))
        self._tplargs = tplargs | {'hitf_work': True, 'hitf_sink': False,
                                   'nvars': efrst.nvars}

        self._edata, vol = [], 0.0
        for ename, eles in intg.system.ele_map.items():
            rname = intg.cfg.get(f'solver-elements-{ename}', 'soln-pts')
            r = get_quadrule(ename, rname, eles.nupts)

            m0 = eles.shape.ubasis.nodal_basis_at(r.pts)
            if not np.allclose(m0, np.eye(eles.nupts)):
                raise ValueError('energy = work-sink requires solution '
                                 'points that form a quadrature rule')

            wts = r.wts[:, None] / eles.rcpdjac_at_np('upts')
            vol += wts.sum()

            self._edata.append((
                [eles.nupts, eles.neles], eles.ploc_at('upts'),
                backend.const_matrix(wts.astype(backend.fpdtype)),
                backend.matrix((2, eles.neles), tags={'align'})
            ))

        comm, rank, root = get_comm_rank_root()
        self._vol = comm.allreduce(vol, op=mpi.SUM)

    @memoize
    def _get_kerns(self, uidx):
        kerns = []
        for (dims, ploc, wts, out), banks in zip(self._edata, self._ele_banks):
            kerns.append(self.backend.pointwise.hitforcingwork(
                tplargs=self._tplargs, dims=dims,
                extrns={k: s for k, (s, v) in self._extrns.items()},
                u=banks[uidx], ploc=ploc, wts=wts, out=out,
                **{k: v for k, (s, v) in self._extrns.items()}
            ))

        return kerns

    def __call__(self, intg):
        kerns = self._get_kerns(intg.idxcurr)
        for k in kerns:
            k.bind(t=intg.tcurr)
        self.backend.run_kernels(kerns)

        local = sum(out.get().sum(axis=1) for *_, out in self._edata)

        comm, rank, root = get_comm_rank_root()
        comm.Allreduce(mpi.IN_PLACE, local, op=mpi.SUM)

        pin, emean = local / self._vol
        return float(pin), float(emean)


class HITForcingPlugin(BaseSolverPlugin):
    name = 'hitforcing'
    systems = 'euler|navier-stokes'
    dimensions = '3'

    def __init__(self, intg, cfgsect):
        super().__init__(intg, cfgsect)

        cfg, sect = self.cfg, cfgsect

        energy = cfg.get(sect, 'energy', 'none')
        boxlen = cfg.getfloat(sect, 'box-length', 2*math.pi)
        if energy not in {'none', 'work', 'work-sink'}:
            raise ValueError('Invalid energy source; must be none, work or '
                             'work-sink')

        inp = {k: cfg.get(sect, k, v) for k, v in OUForcing.KEYS.items()}
        self.coeffs = OUForcing(inp, boxlen)
        self.dtk = dtk = self.coeffs.dt
        nmodes = len(self.coeffs.modes)

        # Knot rows needed to cover all stage times of one step
        dtmax = getattr(intg, 'dtmax', float('inf'))
        dtref = dtmax if math.isfinite(dtmax) else intg.dt
        nrow = max(2, math.ceil(2*dtref / dtk) + 1)
        self.nrow = nrow = cfg.getint(sect, 'knot-window', nrow)

        # Per-knot coefficients in single precision; window start in full
        backend = intg.backend
        self._coef = backend.matrix((nrow, 12*nmodes), dtype=np.float32)
        self._t0 = backend.matrix((1, 1))
        self._n0 = None

        # The sequence is recursive, so the window is filled in setup() once a
        # checkpointed state, if any, has been restored (on restart plugins
        # are not called before the first step)
        self._tinit = (intg.tcurr, intg.dt)

        # Momentum source rho*f with the local density, as FLASH applies it
        tplargs = {
            'hitf_modes': self.coeffs.modes.tolist(), 'hitf_nrow': nrow,
            'hitf_rdtk': 1 / dtk, 'hitf_kscale': 2*math.pi / boxlen,
            'hitf_work': energy != 'none', 'hitf_sink': energy == 'work-sink',
            'hitf_rhoref': None
        }

        extrns = {
            'hitf_c': (f'in broadcast float[{nrow}][{12*nmodes}]', self._coef),
            'hitf_t0': ('in broadcast fpdtype_t[1][1]', self._t0)
        }

        # Homogeneous sink Lambda = <rho u.f>_V, measured from the solution
        self._sink = energy == 'work-sink'
        if self._sink:
            self._lam = backend.matrix((1, 1))
            self._work = EnergySink(intg, tplargs, dict(extrns))
            self._tprev = None
            self._init_stats(intg)

            # Lambda can only be measured once the backend is committed;
            # fresh runs then call plugins, restarts do not, so evaluate it
            # ahead of the first RHS evaluation instead
            def first_rhs(*args):
                del intg.system.rhs
                self._update_sink(intg)
                intg.system.rhs(*args)

            intg.system.rhs = first_rhs

            extrns['hitf_lam'] = ('in broadcast fpdtype_t[1][1]', self._lam)

        for eles in intg.system.ele_map.values():
            eles.add_src_macro('pyfr.plugins.solver.kernels.hitforcing',
                               'hitforcing', tplargs, ploc=True, soln=True)
            for name, (spec, value) in extrns.items():
                eles.set_external(name, spec, value=value)

    def setup(self, sdata, prevcfg, serialiser):
        # Continue the recursive sequence from the checkpointed OU vector
        # and generator state; without one (fresh run, or a file written
        # without it) the sequence is replayed deterministically from st_seed
        comm, rank, root = get_comm_rank_root()
        if rank == root and sdata is not None:
            self.coeffs.restore(json.loads(bytes(np.asarray(sdata)).decode()))
        self._update(*self._tinit)

        def datafn():
            doc = self.coeffs.state(self._n0)
            return np.frombuffer(json.dumps(doc).encode(), dtype=np.uint8)

        serialiser.register(self.sprefix, datafn if rank == root else None)

    def __call__(self, intg):
        self._update(intg.tcurr, intg.dt)

        if self._sink:
            self._update_sink(intg)

    def _init_stats(self, intg):
        comm, rank, root = get_comm_rank_root()

        # Optional record of P_in, the Lambda applied over the preceding
        # step, <rho E>_V and the residual of the mean energy budget
        if rank == root and self.cfg.hasopt(self.cfgsect, 'file'):
            self._stats = init_csv(self.cfg, self.cfgsect,
                                   't,p_in,lambda,e_mean,residual', nflush=1,
                                   isrestart=intg.isrestart)
        else:
            self._stats = None

    def _update_sink(self, intg):
        t = intg.tcurr

        # Plugins can be called more than once at the same time
        if self._tprev is not None and t - self._tprev <= self.tol:
            return

        pin, emean = self._work(intg)

        if self._stats:
            if self._tprev is None:
                lam = res = float('nan')
            else:
                # d<rho E>/dt - (P_in - Lambda) over the step, with the
                # trapezoidal mean of P_in and Lambda = P_in(t_n-1)
                tp, lam, ep = self._tprev, self._pprev, self._eprev
                res = (emean - ep) / (t - tp) - 0.5*(pin - lam)

            self._stats(t, pin, lam, emean, res)

        # Hold Lambda = P_in(t_n) over the step t_n -> t_n+1
        self._lam.set(np.array([[pin]]))
        self._tprev, self._pprev, self._eprev = t, pin, emean

    def _update(self, tcurr, dt):
        n0 = math.floor(tcurr / self.dtk)

        if math.floor((tcurr + dt) / self.dtk) - n0 > self.nrow - 1:
            raise RuntimeError('Time step spans too many forcing records; '
                               'increase knot-window')

        # Coefficients only change when the window moves
        if n0 != self._n0:
            # Computed on the root rank so all ranks see identical bits
            comm, rank, root = get_comm_rank_root()
            if rank == root:
                buf = self.coeffs.window(n0, self.nrow)
            else:
                buf = np.empty((self.nrow, 12*len(self.coeffs.modes)))
            comm.Bcast(buf, root=root)

            self._coef.set(buf)
            self._t0.set(np.array([[n0*self.dtk]]))
            self._n0 = n0
