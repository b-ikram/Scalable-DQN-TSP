import unittest
import math
from copy import deepcopy
import numpy as np
import torch
from tsp_dqn.environnement import TSPEnv, gym, longueur_tournee, tournee_valide, plus_proche_voisin
from tsp_dqn.agents import (QNetwork, QGeometrique, ReplayBuffer, choisir_action,
                           cible_dqn, cible_double, apprendre, apprendre_geometrique,
                           potentiel, nombre_parametres)
from tsp_dqn.entrainement import evaluer


class TestTSP(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(1)
        self.carre = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)

    def test_tournee(self):
        env = TSPEnv(4)
        s, info = env.reset(seed=7, options={'points': self.carre})
        self.assertEqual(s.shape, (4, 10))
        self.assertEqual(info['action_mask'].tolist(), [False, True, True, True])
        _, r, fin, trunc, info = env.step(0)
        self.assertEqual(r, -1.5)
        self.assertFalse(fin or trunc)
        total = 0.
        for a in [1, 2, 3]:
            _, r, fin, trunc, info = env.step(a)
            total += r
        self.assertTrue(fin and not trunc and info['success'])
        self.assertTrue(tournee_valide(info['tour'], 4))
        self.assertAlmostEqual(info['distance'], 4.)
        self.assertAlmostEqual(total, -4.)
        env.reset(options={'points': self.carre})
        for _ in range(16):
            _, r, fin, trunc, info = env.step(0)
        self.assertTrue(fin and not trunc and not info['success'])
        self.assertEqual(r, -7.5)
        a, _ = env.reset(seed=42)
        b, _ = env.reset(seed=42)
        np.testing.assert_array_equal(a, b)

    @unittest.skipIf(gym is None, 'Gymnasium non installé')
    def test_gymnasium(self):
        from gymnasium.utils.env_checker import check_env
        check_env(TSPEnv(10), skip_render_check=True)

    def test_cibles(self):
        r = torch.tensor([-1., -3.])
        fin = torch.tensor([False, True])
        mask = torch.tensor([[False, True, True], [False, False, False]])
        q = torch.tensor([[100., -2., -4.], [10., 20., 30.]])
        torch.testing.assert_close(cible_dqn(r, fin, q, mask), torch.tensor([-3., -3.]))
        torch.testing.assert_close(cible_dqn(r, fin, q), torch.tensor([99., -3.]))
        target = torch.tensor([[100., -5., -1.], [10., 20., 30.]])
        torch.testing.assert_close(cible_double(r, fin, torch.ones(2), q, target, mask), torch.tensor([-6., -3.]))

    def test_masque_et_parametres(self):
        for n in [10, 20, 50]:
            s, _ = TSPEnv(n).reset(seed=8)
            q = QNetwork(n, True)
            rng = np.random.default_rng(9)
            for eps in [0., 1.]:
                for _ in range(20):
                    self.assertNotEqual(choisir_action(q, s, eps, True, rng), 0)
            self.assertEqual(nombre_parametres(q), 5633)
            self.assertEqual(nombre_parametres(QGeometrique()), 9393)
            g = QGeometrique()
            r = evaluer(g, [s[:, :2]], True)[0]
            self.assertEqual(r['tour'], plus_proche_voisin(s[:, :2]))
            perm = rng.permutation(n)
            torch.testing.assert_close(g(torch.tensor(s[None, perm])), g(torch.tensor(s[None]))[:, perm], atol=1e-5, rtol=1e-5)

    def test_potentiel(self):
        env = TSPEnv(4)
        env.reset(options={'points': self.carre})
        phi0 = phi = potentiel(env)
        guide = brut = 0.
        for a in [2, 1, 3]:
            _, r, done, _, _ = env.step(a)
            suivant = potentiel(env)
            guide += r + suivant - phi
            brut += r
            phi = suivant
        self.assertTrue(done)
        self.assertEqual(phi, 0.)
        self.assertAlmostEqual(guide, brut - phi0)

    def test_apprentissage(self):
        for geom in [False, True]:
            env = TSPEnv(4)
            rng = np.random.default_rng(3)
            buffer = ReplayBuffer(80, 4, rng)
            for i in range(25):
                s, _ = env.reset(seed=i)
                for a in [1, 2, 3]:
                    s2, r, done, _, _ = env.step(a)
                    buffer.add(s, a, r, s2, done)
                    s = s2
            q = QGeometrique() if geom else QNetwork(4, False)
            cible = deepcopy(q).requires_grad_(False)
            opt = torch.optim.AdamW(q.parameters(), lr=5e-4)
            avant = [p.detach().clone() for p in q.parameters()]
            loss = apprendre_geometrique(q, cible, opt, buffer) if geom else apprendre(q, cible, opt, buffer, True)
            self.assertTrue(math.isfinite(loss))
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(avant, q.parameters())))
            self.assertTrue(all(p.grad is None for p in cible.parameters()))


if __name__ == '__main__':
    unittest.main()
