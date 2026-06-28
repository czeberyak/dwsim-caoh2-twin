import numpy as np
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class IIoTNoiseInjector:
    """
    Инжектор физического шума для имитации сигналов АСУТП.
    Добавляет аддитивный (сенсоры) и мультипликативный (расходомеры) шум.
    """
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        
    def apply_sensor_noise(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Применяет шум к целевым переменным (Ground Truth -> Measured).
        Предполагается, что df содержит 'чистые' столбцы из DWSIM.
        """
        df_noisy = df.copy()
        
        # 1. Температура (Термопара T_max) - Аддитивный Гаусс
        # sigma = 0.5 °C
        if 't_max_clean' in df_noisy.columns:
            noise_t = self.rng.normal(0, 0.5, size=len(df_noisy))
            df_noisy['t_max'] = df_noisy['t_max_clean'] + noise_t
            logging.info("Добавлен шум термопары (sigma=0.5 °C)")
            
        # 2. Влажность (ИК-анализатор moisture_pct) - Аддитивный Гаусс
        # sigma = 0.3 %
        if 'moisture_clean' in df_noisy.columns:
            noise_m = self.rng.normal(0, 0.3, size=len(df_noisy))
            # Влажность не может быть отрицательной
            df_noisy['moisture_pct'] = np.clip(df_noisy['moisture_clean'] + noise_m, 0.0, None)
            logging.info("Добавлен шум ИК-анализатора (sigma=0.3 %)")
            
        # 3. Расходы (Мультипликативный шум, 1%)
        for col in ['w_cao', 'mdot_feed']:
            if col in df_noisy.columns:
                # 1% отклонение
                noise_mult = self.rng.normal(1.0, 0.01, size=len(df_noisy))
                df_noisy[f'{col}_measured'] = df_noisy[col] * noise_mult
                logging.info(f"Добавлен мультипликативный шум расходомера для {col}")
                
        return df_noisy

    def simulate_sensor_drift(self, df: pd.DataFrame, target_col: str, drift_rate: float = 0.01) -> pd.DataFrame:
        """
        Опционально: Имитация дрейфа датчика со временем (линейное смещение).
        """
        df_drift = df.copy()
        n = len(df_drift)
        drift = np.linspace(0, drift_rate * n, n)
        df_drift[f'{target_col}_drifted'] = df_drift[target_col] + drift
        return df_drift