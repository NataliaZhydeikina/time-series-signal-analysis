import os
import numpy as np
import math as mt
import matplotlib.pyplot as plt
import pandas as pd

'''
Виконала: Жидейкіна Наталія
Homework_2, варіант 11:
Закони зміни похибки – нормальний, рівномірний;
Закони зміни досліджуваного процесу – кубічний, лінійний.
Реальні дані – 3 показники (Купівля, Продаж, КурсНбу).
'''


# ------------------------ ФУНКЦІЯ парсингу реальних даних --------------------------
def file_parsing(URL, File_name, Data_name):
    if not os.path.exists(File_name):
        raise FileNotFoundError(f"Файл '{File_name}' не знайдено. Покладіть файл у папку зі скриптом.")
    d = pd.read_excel(File_name)
    S_real = np.array(d[Data_name].values, dtype=float)
    print('Джерело даних: ', URL)
    return S_real


# ---------------------- ФУНКЦІЇ тестової адитивної моделі -------------------------
def randomAM(n, iter, nAV):
    SAV = np.zeros((nAV), dtype=int)
    for i in range(nAV):
        SAV[i] = mt.ceil(np.random.randint(1, iter - 1))
    return SAV


def randoNORM(dm, dsig, iter):
    S = np.random.normal(dm, dsig, iter)
    mS = np.median(S)
    dS = np.var(S)
    scvS = mt.sqrt(dS)
    print('------- статистичні характеристики НОРМАЛЬНОЇ похибки вимірів -----')
    print('математичне сподівання ВВ =', mS)
    print('дисперсія ВВ =', dS)
    print('СКВ ВВ =', scvS)
    print('------------------------------------------------------------------')
    return S


def randoUNIFORM(low, high, iter):
    S = np.random.uniform(low, high, iter)
    mS = np.median(S)
    dS = np.var(S)
    scvS = mt.sqrt(dS)
    print('------- статистичні характеристики РІВНОМІРНОЇ похибки вимірів -----')
    print('математичне сподівання ВВ =', mS)
    print('дисперсія ВВ =', dS)
    print('СКВ ВВ =', scvS)
    print('------------------------------------------------------------------')
    return S


def Model_Cubic(n):
    S0 = np.zeros((n))
    for i in range(n):
        S0[i] = 0.0000000005 * i * i * i
    return S0


def Model_Linear(n):
    S0 = np.zeros((n))
    for i in range(n):
        S0[i] = 0.005 * i
    return S0


def Model_NORM(SN, S0N):
    return S0N + SN


def Model_NORM_AV(S0, SV, SAV, nAV, Q_AV, dsig):
    SV_AV = SV.copy()
    SSAV = np.random.normal(0, Q_AV * dsig, nAV)
    for i in range(nAV):
        k = int(SAV[i])
        if k < len(SV_AV):
            SV_AV[k] = S0[k] + SSAV[i]
    return SV_AV


# ----- коефіцієнт детермінації R² --------
def r2_score(y_true, y_pred):
    y_pred = np.array(y_pred).flatten()
    numerator   = np.sum((y_true - y_pred) ** 2)
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    if denominator == 0:
        return 0.0
    return float(1 - numerator / denominator)


# ----- статистичні характеристики вхідної вибірки --------
def Stat_characteristics_in(SL, Text):
    Yout, _ = MNK_Polynomial_Fit(SL, 2)
    iter = len(SL)
    SL0 = SL - Yout.flatten()
    mS = np.median(SL0)
    dS = np.var(SL0)
    scvS = mt.sqrt(dS)
    print('------------', Text, '-------------')
    print('кількість елементів вибірки=', iter)
    print('математичне сподівання ВВ=', mS)
    print('дисперсія ВВ =', dS)
    print('СКВ ВВ=', scvS)
    print('-----------------------------------------------------')


# ----- статистичні характеристики лінії тренда --------
def Stat_characteristics_out(SL_in, SL, Text):
    Yout, _ = MNK_Polynomial_Fit(SL, 2)
    iter = len(SL)
    SL0 = SL - Yout.flatten()
    mS = np.median(SL0)
    dS = np.var(SL0)
    scvS = mt.sqrt(dS)
    Delta_avg = np.mean(np.abs(SL_in - Yout.flatten()))
    print('------------', Text, '-------------')
    print('кількість елементів вибірки=', iter)
    print('математичне сподівання ВВ=', mS)
    print('дисперсія ВВ =', dS)
    print('СКВ ВВ=', scvS)
    print('динамічна похибка моделі (MAE)=', Delta_avg)
    print('-----------------------------------------------------')


# ----- статистичні характеристики екстраполяції --------
def Stat_characteristics_extrapol(koef, SL, degree, Text):
    Yout, _ = MNK_Polynomial_Fit(SL, degree)
    SL0 = SL - Yout.flatten()
    scvS = mt.sqrt(np.var(SL0))
    print('------------', Text, '-------------')
    print('СКВ залишків=', scvS)
    print('довірчий інтервал прогнозу (СКВ × koef)=', scvS * koef)
    print('-----------------------------------------------------')


# ------------- МНК поліноміальна регресія довільного ступеня -------------
def MNK_Polynomial_Fit(S0, degree):
    n = len(S0)
    Yin = np.array(S0, dtype=float).reshape((n, 1))
    F = np.ones((n, degree + 1))
    for i in range(n):
        for deg in range(1, degree + 1):
            F[i, deg] = float(i ** deg)  # формування матриці Вандермонда
    FT = F.T
    try:
        C = np.linalg.inv(FT.dot(F)).dot(FT).dot(Yin)
    except np.linalg.LinAlgError:
        C = np.linalg.pinv(F).dot(Yin)  # псевдообернена при виродженій матриці
    return F.dot(C), C.flatten()


# ------------- МНК: коефіцієнт нахилу для детекції АВ -------------
def MNK_AV_Detect(S0):
    _, coeffs = MNK_Polynomial_Fit(S0, 2)
    return coeffs[1]


# ---------------------------  МНК прогнозування  -------------------------------
def MNK_Polynomial_Extrapol(S0, degree, steps):
    n = len(S0)
    _, coeffs = MNK_Polynomial_Fit(S0, degree)
    Yout = np.zeros(n + steps)
    for i in range(n + steps):
        for deg in range(degree + 1):
            Yout[i] += coeffs[deg] * (i ** deg)
    print('Регресійна модель (ступінь', degree, '):')
    print('коефіцієнти =', [round(c, 6) for c in coeffs])
    return Yout


# ------------------------------ Виявлення АВ методом medium -------------------------------------
def Sliding_Window_AV_Detect_medium(S0, n_Wind, Q, base_sigma):
    S0_cleaned = S0.copy()
    n = len(S0_cleaned)
    j_Wind = (n - n_Wind) + 1
    for j in range(j_Wind):
        window = S0_cleaned[j: j + n_Wind]
        mS   = np.median(window)
        scvS = mt.sqrt(np.var(window))
        if scvS > Q * base_sigma:
            for i in range(n_Wind):
                if abs(S0_cleaned[j + i] - mS) > base_sigma:
                    S0_cleaned[j + i] = mS
    return S0_cleaned


# ------------------------------ Виявлення АВ за МНК -------------------------------------
def Sliding_Window_AV_Detect_MNK(S0, Q, n_Wind):
    S0_cleaned = S0.copy()
    n = len(S0_cleaned)
    j_Wind = mt.ceil(n - n_Wind) + 1
    Speed_standart = MNK_AV_Detect(S0_cleaned)
    Yout_S0, _ = MNK_Polynomial_Fit(S0_cleaned, 2)
    Yout_flat = Yout_S0.flatten()
    for j in range(j_Wind):
        window = S0_cleaned[j: j + n_Wind]
        scvS = mt.sqrt(np.var(window))
        Speed_standart_1 = abs(Speed_standart * mt.sqrt(n))
        Speed_1 = abs(Q * Speed_standart * mt.sqrt(n_Wind) * scvS)
        if Speed_1 > Speed_standart_1:
            for i in range(n_Wind):
                S0_cleaned[j + i] = Yout_flat[j + i]
    return S0_cleaned


# ------------------------------ Виявлення АВ медіанним ковзним вікном -------------------------------------
def Sliding_Window_AV_Detect_sliding_wind(S0, n_Wind):
    n = len(S0)
    S0_Midi = S0.copy()
    half = n_Wind // 2
    for i in range(half, n - half):
        S0_Midi[i] = np.median(S0[i - half: i + half + 1])  # центроване вікно
    return S0_Midi


# *** Виявлення АВ фільтром Гемпеля (бонусне завдання) ***
def AV_Detect_Hampel(S0, n_Wind=7, t0=3):
    S0_cleaned = S0.copy()
    n = len(S0)
    half = n_Wind // 2
    for i in range(half, n - half):
        window = S0[i - half: i + half + 1]
        md  = np.median(window)
        mad = np.median(np.abs(window - md))
        sigma = 1.4826 * mad
        if sigma == 0:
            sigma = 1e-6
        if abs(S0[i] - md) > t0 * sigma:
            S0_cleaned[i] = md
    return S0_cleaned


# --------------- графіки результатів ---------------------------
def Plot_results(S0_L, SV_AV_L, SV_clean_L, Yout_L, Yout_ext_L, Text):
    plt.clf()
    n = len(SV_clean_L)
    Yout_flat = np.array(Yout_L).flatten()
    plt.plot(SV_AV_L,   label='Виміри з АВ',  color='lightgray', linewidth=0.8)
    plt.plot(SV_clean_L, label='Очищені дані', color='steelblue')
    if S0_L is not None:
        plt.plot(S0_L, label='Ідеальний тренд', color='green', linestyle='--')
    plt.plot(range(n), Yout_flat[:n], label='МНК регресія', color='red', linewidth=2)
    if Yout_ext_L is not None:
        ext = np.array(Yout_ext_L).flatten()
        plt.plot(range(n, len(ext)), ext[n:], label='Прогноз', color='orange', linestyle='--')
        plt.axvline(x=n, color='blue', linestyle=':', alpha=0.6)
    plt.ylabel(Text)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


# -------------------------------- ОБРОБКА ОДНІЄЇ КОМБІНАЦІЇ ------------------------------
def process_combination(label, SV_AV, n, base_sigma, S0_ideal=None):
    koef = mt.ceil(n * 0.5)

    print('\n' + '='*60)
    print(' ', label)
    print('='*60)

    # статистичні характеристики вхідних даних
    Stat_characteristics_in(SV_AV, label + ' (з АВ)')

    # очищення від АВ чотирма методами
    S_medium  = Sliding_Window_AV_Detect_medium(SV_AV, 5, 1.6, base_sigma)
    S_mnk     = Sliding_Window_AV_Detect_MNK(SV_AV, 7, 5)
    S_sliding = Sliding_Window_AV_Detect_sliding_wind(SV_AV, 5)
    S_hampel  = AV_Detect_Hampel(SV_AV)  # бонусний алгоритм

    # порівняння методів за R² при ступені 2
    methods = [('Medium', S_medium), ('MNK', S_mnk),
               ('Медіана', S_sliding), ('Hampel*', S_hampel)]

    best_name = ''
    best_S    = S_medium
    best_r2   = -9999

    print('\nПорівняння методів очищення (R², ступінь 2):')
    for name, S_cl in methods:
        Yout, _ = MNK_Polynomial_Fit(S_cl, 2)
        r2 = r2_score(S_cl, Yout.flatten())
        print('  ', name, '-> R² =', round(r2, 4))
        if r2 > best_r2:
            best_r2  = r2
            best_name = name
            best_S   = S_cl

    print('Кращий метод:', best_name, '| R² =', round(best_r2, 4))
    Stat_characteristics_out(SV_AV, best_S, 'Вибірка очищена [' + best_name + ']')

    # підбір оптимального ступеня полінома (1–5)
    best_deg   = 1
    best_r2_deg = -9999
    print('\nПідбір ступеня полінома (1-5):')
    for deg in range(1, 6):
        Yout, _ = MNK_Polynomial_Fit(best_S, deg)
        r2 = r2_score(best_S, Yout.flatten())
        print('  ступінь', deg, '-> R² =', round(r2, 4))
        if r2 > best_r2_deg:
            best_r2_deg = r2
            best_deg    = deg

    print('Оптимальний ступінь:', best_deg, '| R² =', round(best_r2_deg, 4))

    # МНК регресія з оптимальним ступенем
    Yout_best, coeffs = MNK_Polynomial_Fit(best_S, best_deg)
    print('Коефіцієнти МНК:', [round(c, 6) for c in coeffs])

    # прогнозування (екстраполяція)
    Y_extrapol = MNK_Polynomial_Extrapol(best_S, best_deg, koef)
    Stat_characteristics_extrapol(koef, best_S, best_deg, 'МНК прогноз ' + label)

    # верифікація
    Stat_characteristics_out(SV_AV, best_S,
                             'Верифікація [' + best_name + ', ступінь ' + str(best_deg) + ']')

    # графік
    Plot_results(S0_ideal, SV_AV, best_S, Yout_best, Y_extrapol,
                 label + ' [' + best_name + ', пол.' + str(best_deg) + ']')


# -------------------------------- БЛОК ГОЛОВНИХ ВИКЛИКІВ ------------------------------
if __name__ == '__main__':

    np.random.seed(42)

    # параметри (варіант 11)
    n    = 10000
    Q_AV = 3
    nAV  = int(n * 10 / 100)  # 10% аномалій від обсягу вибірки

    dsig  = 5.0
    low_b = -8.0
    high_b =  8.0
    dsig_u = (high_b - low_b) / (2 * mt.sqrt(3))

    SAV = randomAM(n, n, nAV)
    S0_cubic  = Model_Cubic(n)
    S0_linear = Model_Linear(n)

    # --- Комбінація 1: Кубічний тренд + Нормальний шум ---
    S_norm = randoNORM(0, dsig, n)
    SV_c_n = Model_NORM(S_norm, S0_cubic)
    SV_c_n_AV = Model_NORM_AV(S0_cubic, SV_c_n, SAV, nAV, Q_AV, dsig)
    process_combination('Кубічний тренд + Норм. шум', SV_c_n_AV, n, dsig, S0_cubic)

    # --- Комбінація 2: Кубічний тренд + Рівномірний шум ---
    S_unif = randoUNIFORM(low_b, high_b, n)
    SV_c_u = Model_NORM(S_unif, S0_cubic)
    SV_c_u_AV = Model_NORM_AV(S0_cubic, SV_c_u, SAV, nAV, Q_AV, dsig_u)
    process_combination('Кубічний тренд + Рівном. шум', SV_c_u_AV, n, dsig_u, S0_cubic)

    # --- Комбінація 3: Лінійний тренд + Нормальний шум ---
    S_norm2 = randoNORM(0, dsig, n)
    SV_l_n = Model_NORM(S_norm2, S0_linear)
    SV_l_n_AV = Model_NORM_AV(S0_linear, SV_l_n, SAV, nAV, Q_AV, dsig)
    process_combination('Лінійний тренд + Норм. шум', SV_l_n_AV, n, dsig, S0_linear)

    # --- Комбінація 4: Лінійний тренд + Рівномірний шум ---
    S_unif2 = randoUNIFORM(low_b, high_b, n)
    SV_l_u = Model_NORM(S_unif2, S0_linear)
    SV_l_u_AV = Model_NORM_AV(S0_linear, SV_l_u, SAV, nAV, Q_AV, dsig_u)
    process_combination('Лінійний тренд + Рівном. шум', SV_l_u_AV, n, dsig_u, S0_linear)

    #  --- РЕАЛЬНІ ДАНІ: 3 показники Ощадбанку (USD) ---

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    XLS_FILE = os.path.join(SCRIPT_DIR, 'Oschadbank (USD).xls')

    indicators = ['Купівля', 'Продаж', 'КурсНбу']
    for ind in indicators:
        try:
            SV_Real = file_parsing('https://www.oschadbank.ua/rates-archive', XLS_FILE, ind)
            n_real  = len(SV_Real)
            dsig_real = float(np.std(SV_Real)) * 0.2
            process_combination('Реальні дані – ' + ind, SV_Real, n_real, dsig_real)
        except Exception as e:
            print('[ПОМИЛКА]', ind, ':', e)
