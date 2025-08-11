from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

class MachineLearning:
    def __init__(self):
        print("╔" + "═" * 58 + "╗")
        print("║" + " " * 18 + "ML FLOW ANALYSIS" + " " * 23 + "║")
        print("╚" + "═" * 58 + "╝")
        print("\n🔄 Loading dataset...")

        # Load & shuffle dataset
        df = pd.read_csv('FlowStatsfile.csv').sample(frac=1, random_state=42).reset_index(drop=True)

        # Clean IP columns (if they are strings)
        for col in [2, 3, 5]:
            if df.iloc[:, col].dtype == object:
                df.iloc[:, col] = df.iloc[:, col].str.replace('.', '', regex=False)

        # Features & labels
        X = df.iloc[:, :-1].astype('float64').values
        y = df.iloc[:, -1].values

        # Stratified split to keep same class ratio in train & test
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        
        print(f"✅ Dataset loaded successfully!")
        print(f"   📊 Training samples: {len(self.X_train)}")
        print(f"   📊 Testing samples: {len(self.X_test)}")

    def run_model(self, model, name):
        print("\n" + "┌" + "─" * 58 + "┐")
        print(f"│ 🤖 {name:<51} │")
        print("└" + "─" * 58 + "┘")

        start = datetime.now()
        model.fit(self.X_train, self.y_train)
        y_pred = model.predict(self.X_test)
        end = datetime.now()

        # Confusion matrix
        print("\n📈 Confusion Matrix:")
        print("┌" + "─" * 25 + "┐")
        cm = confusion_matrix(self.y_test, y_pred)
        for row in cm:
            print("│ " + " ".join(f"{val:>6}" for val in row) + "   │")
        print("└" + "─" * 25 + "┘")

        acc = accuracy_score(self.y_test, y_pred)
        print(f"\n📊 Performance Metrics:")
        print(f"   ✅ Success Accuracy: {acc * 100:>6.2f}%")
        print(f"   ❌ Fail Accuracy:    {(1 - acc) * 100:>6.2f}%")
        print(f"   ⏱️  Training Time:    {end - start}")

    def run_all(self):
        models = [
            (LogisticRegression(solver='liblinear', random_state=42), "Logistic Regression"),
            (KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2), "K-Nearest Neighbors"),
            (GaussianNB(), "Naive Bayes"),
            (DecisionTreeClassifier(criterion='entropy', random_state=42), "Decision Tree"),
            (RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=42), "Random Forest")
        ]
        
        for model, name in models:
            self.run_model(model, name)

def main():
    start_script = datetime.now()
    ml = MachineLearning()
    ml.run_all()
    
    print("\n" + "┌" + "─" * 58 + "┐")
    print(f"│ ⏰ Total Execution Time: {str(datetime.now() - start_script):<30} │")
    print("└" + "─" * 58 + "┘")
    print("\n🎉 Analysis Complete!")

if __name__ == "__main__":
    main()