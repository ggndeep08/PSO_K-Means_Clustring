import numpy as np
from sklearn.cluster import KMeans
from objective import evaluate_solution


class PSO:
    def __init__(self, X, k, n_particles=60, n_iterations=120):
        self.X = X
        self.k = k
        self.n_particles = n_particles
        self.n_iterations = n_iterations

        self.dim = k * X.shape[1]

        self.w_max = 0.9
        self.w_min = 0.4
        self.c1 = 2.0
        self.c2 = 2.0
        self.v_max = 0.5

        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X)
        init_centers = kmeans.cluster_centers_.flatten()

        self.particles = np.random.randn(n_particles, self.dim)
        self.particles[0] = init_centers

        self.velocities = np.random.randn(n_particles, self.dim)

        self.pbest = self.particles.copy()
        self.pbest_scores = np.full(n_particles, -np.inf)

        self.gbest = self.particles[0].copy()
        self.gbest_score = evaluate_solution(X, self.gbest, k)

    def optimize(self):

        prev_best = -1

        for iteration in range(self.n_iterations):

            w = self.w_max - (self.w_max - self.w_min) * (iteration / self.n_iterations)

            for i in range(self.n_particles):

                score = evaluate_solution(self.X, self.particles[i], self.k)

                
                if score == -1:
                    continue

                
                if score > self.pbest_scores[i]:
                    self.pbest_scores[i] = score
                    self.pbest[i] = self.particles[i].copy()

                
                if score > self.gbest_score:
                    self.gbest_score = score
                    self.gbest = self.particles[i].copy()

            if iteration > 40 and abs(prev_best - self.gbest_score) < 1e-4:
                print(f"⏹ Early stopping at iteration {iteration}")
                break

            prev_best = self.gbest_score

            for i in range(self.n_particles):
                r1 = np.random.rand()
                r2 = np.random.rand()

                self.velocities[i] = (
                    w * self.velocities[i]
                    + self.c1 * r1 * (self.pbest[i] - self.particles[i])
                    + self.c2 * r2 * (self.gbest - self.particles[i])
                )

                self.velocities[i] = np.clip(self.velocities[i], -self.v_max, self.v_max) #PREVENTS EXPLOSION

                self.particles[i] += self.velocities[i]

        return self.gbest.reshape(self.k, -1), self.gbest_score