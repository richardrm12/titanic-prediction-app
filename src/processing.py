import pandas as pd

# Función para limpiar y preparar los datos
def limpiar_datos(df):
    if 'Fare' in df.columns:
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())

    medias_por_clase = df.groupby('Pclass')['Age'].median().to_dict()
    
    def imputar_dinamico(fila):
        if pd.isnull(fila['Age']):
            return medias_por_clase[fila['Pclass']]
        return fila['Age']

    df['Age'] = df.apply(imputar_dinamico, axis=1)
    df['Age'] = df['Age'].astype(int)
    
    sex = pd.get_dummies(df['Sex'], drop_first=True).astype(int)
    embark = pd.get_dummies(df['Embarked'], drop_first=True).astype(int)
    

    for col in ['Q', 'S']:
        if col not in embark.columns:
            embark[col] = 0

    df = pd.concat([df, sex, embark], axis=1)
    
    columnas_a_borrar = ['Sex', 'Embarked', 'Name', 'Ticket', 'PassengerId', 'Cabin']
    df.drop(columnas_a_borrar, axis=1, errors='ignore', inplace=True)

    df.fillna(0, inplace=True) 
    
    return df