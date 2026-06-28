import numpy as np
import pandas as pd
from scipy.stats import qmc
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class LHSSampler:
    """
    Генератор плана эксперимента (Latin Hypercube Sampling) для DWSIM.
    Определяет пространство входных параметров для гашения извести.
    """
    def __init__(self, seed: int = 42):
        self.seed = seed
        # Границы параметров [min, max]
        self.bounds = {
            'w_cao': (0.88, 0.98),       # Массовая доля активного CaO в сырье
            'alpha_cao': (70.0, 95.0),   # Степень конверсии/активность, %
            't_water': (5.0, 30.0),      # Температура воды на входе, °C
            'mdot_feed': (50.0, 200.0)   # Массовый расход, кг/ч
        }
        
    def generate_design(self, n_samples: int = 1000) -> pd.DataFrame:
        """Генерирует LHS матрицу и масштабирует её под физические границы."""
        logging.info(f"Генерация LHS дизайна на {n_samples} точек...")
        
        sampler = qmc.LatinHypercube(d=len(self.bounds), seed=self.seed)
        # Unit cube [0, 1]
        unit_samples = sampler.random(n=n_samples)
        
        # Масштабирование к физическим границам
        lower_bounds = np.array([v[0] for v in self.bounds.values()])
        upper_bounds = np.array([v[1] for v in self.bounds.values()])
        
        scaled_samples = qmc.scale(unit_samples, lower_bounds, upper_bounds)
        
        df = pd.DataFrame(scaled_samples, columns=self.bounds.keys())
        
        # Добавляем ID эксперимента для трекинга в DWSIM
        df.insert(0, 'exp_id', [f"EXP_{i:04d}" for i in range(1, n_samples + 1)])
        
        return df

if __name__ == "__main__":
    # Генерация и сохранение
    sampler = LHSSampler(seed=42)
    design_df = sampler.generate_design(n_samples=500) # 500 точек для DWSIM GUI
    
    out_dir = "data/processed"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "lhs_design_matrix.csv")
    
    design_df.to_csv(out_path, index=False)
    logging.info(f"Матрица плана сохранена в {out_path}")
    logging.info("Следующий шаг: загрузить этот CSV в DWSIM Sensitivity Analysis и экспортировать результаты (T_max, moisture) в data/raw/")