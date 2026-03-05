import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load Data ──────────────────────────────────────────────
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print("✅ Dataset Loaded! Shape:", df.shape)

# ── 2. Basic Info ─────────────────────────────────────────────
print("\n📊 Basic Stats:")
print(df.describe())
print("\n❓ Missing Values:")
print(df.isnull().sum())

# ── 3. Setup Plot Style ───────────────────────────────────────
sns.set_theme(style="darkgrid")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("🚢 Titanic EDA Dashboard", fontsize=20, fontweight='bold')

# ── 4. Plot 1: Survival Count ─────────────────────────────────
sns.countplot(x='Survived', data=df, palette='Set2', ax=axes[0,0])
axes[0,0].set_title('Survival Count')
axes[0,0].set_xticklabels(['Did Not Survive', 'Survived'])

# ── 5. Plot 2: Survival by Gender ────────────────────────────
sns.countplot(x='Sex', hue='Survived', data=df, palette='Set1', ax=axes[0,1])
axes[0,1].set_title('Survival by Gender')
axes[0,1].legend(['Did Not Survive', 'Survived'])

# ── 6. Plot 3: Survival by Class ─────────────────────────────
sns.countplot(x='Pclass', hue='Survived', data=df, palette='Set2', ax=axes[0,2])
axes[0,2].set_title('Survival by Passenger Class')
axes[0,2].set_xlabel('Class (1=First, 2=Second, 3=Third)')

# ── 7. Plot 4: Age Distribution ──────────────────────────────
df['Age'].dropna().plot(kind='hist', bins=30, color='steelblue', ax=axes[1,0])
axes[1,0].set_title('Age Distribution')
axes[1,0].set_xlabel('Age')

# ── 8. Plot 5: Fare Distribution ─────────────────────────────
df['Fare'].plot(kind='hist', bins=40, color='coral', ax=axes[1,1])
axes[1,1].set_title('Fare Distribution')
axes[1,1].set_xlabel('Fare')

# ── 9. Plot 6: Survival by Age ───────────────────────────────
df.boxplot(column='Age', by='Survived', ax=axes[1,2], patch_artist=True)
axes[1,2].set_title('Age vs Survival')
axes[1,2].set_xlabel('Survived (0=No, 1=Yes)')

plt.tight_layout()
plt.savefig('titanic_dashboard.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Dashboard saved as titanic_dashboard.png!")
