from typing import List, Tuple

import pandas as pd


def get_survival_rates() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Grupo": ["Mujer 1a", "Mujer 2a", "Mujer 3a", "Hombre 1a", "Hombre 2a", "Hombre 3a"],
            "Supervivencia": [97, 92, 50, 37, 16, 15],
            "Genero": ["Mujer", "Mujer", "Mujer", "Hombre", "Hombre", "Hombre"],
        }
    )


def get_class_stats() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "Clase": ["1a clase", "2a clase", "3a clase"],
            "Sobrevivieron": [136, 87, 119],
            "Fallecieron": [80, 97, 372],
        }
    )
    return df.melt(id_vars="Clase", var_name="Estado", value_name="Pasajeros")


def encode_embarked(embarked: str) -> Tuple[int, int]:
    code = embarked.split("(")[-1].rstrip(")")
    return (1, 0) if code == "Q" else (0, 1) if code == "S" else (0, 0)


def prepare_input(
    pclass: int, age: float, sibsp: int, parch: int, fare: float, sex: str, embarked: str
) -> pd.DataFrame:
    male = 1 if sex == "Hombre" else 0
    q, s = encode_embarked(embarked)
    return pd.DataFrame(
        [[pclass, age, sibsp, parch, fare, male, q, s]],
        columns=["Pclass", "Age", "SibSp", "Parch", "Fare", "male", "Q", "S"],
    )


def validate_profile(age: float, fare: float, pclass: int, family_total: int) -> Tuple[List[str], List[str]]:
    warnings, notes = [], []
    fare_ranges = {1: (5, 600), 2: (5, 150), 3: (0, 80)}
    fare_min, fare_max = fare_ranges.get(pclass, (0, 1000))

    if age == 0 and family_total == 0:
        warnings.append("Bebe de 0 anos sin acompanantes es inusual.")
    if fare < fare_min:
        notes.append(f"Precio ${fare:.2f} bajo para clase {pclass} (rango historico ~= ${fare_min}-${fare_max}).")
    if fare > fare_max and pclass == 3:
        notes.append(f"Precio ${fare:.2f} alto para tercera clase (rango historico ~= $0-${fare_max}).")
    if family_total > 7:
        warnings.append("Grupos familiares >7 eran muy raros en el Titanic.")

    return warnings, notes


def explain_prediction_factors(sex: str, pclass: int, age: float, family_total: int) -> List[str]:
    factors: List[str] = []

    class_map = {
        1: "Primera clase: en datos históricos tuvo mayor probabilidad de evacuación.",
        2: "Segunda clase: probabilidad intermedia de acceso a botes.",
        3: "Tercera clase: históricamente tuvo menor tasa de supervivencia.",
    }
    factors.append(class_map.get(pclass, "Clase no identificada."))

    if sex == "Mujer":
        factors.append("Género: las mujeres tuvieron mayor supervivencia por prioridad de evacuación.")
    else:
        factors.append("Género: los hombres tuvieron menor prioridad de evacuación.")

    if age < 12:
        factors.append("Edad: los niños solían recibir prioridad en botes.")
    elif age >= 60:
        factors.append("Edad: edades avanzadas suelen reducir capacidad de evacuación rápida.")
    else:
        factors.append("Edad: efecto moderado en comparación con clase y género.")

    if family_total == 0:
        factors.append("Compañía: viajar solo podía dificultar la coordinación durante la evacuación.")
    elif 1 <= family_total <= 3:
        factors.append("Compañía: grupos familiares pequeños suelen tener mejor coordinación.")
    else:
        factors.append("Compañía: grupos grandes suelen tener más dificultad para evacuar juntos.")

    return factors
