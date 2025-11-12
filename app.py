from flask import Flask, render_template, request, redirect, url_for, session, flash
import pandas as pd
import hashlib
from sklearn.feature_extraction.text import TfidfVectorizer
import os, re, random

app = Flask(__name__)
app.secret_key = "mealbot_secret_key_123"

# --- File paths ---
DATA_PATH = r"C:\Users\kokka\OneDrive\Desktop\db for diet\data\final db.csv"
USERS_PATH = os.path.join(os.path.dirname(__file__), 'data', 'users.csv')
USER_RECIPES_PATH = os.path.join(os.path.dirname(__file__), 'data', 'user_recipes.csv')

# --- Load dataset ---
print("Loading dataset from:", DATA_PATH)
df_all = pd.read_csv(DATA_PATH)
print("✅ Dataset loaded successfully:", len(df_all), "recipes")

# --- Detect ingredients column ---
if 'Cleaned-Ingredients' in df_all.columns:
    ing_col = 'Cleaned-Ingredients'
else:
    ing_col = [c for c in df_all.columns if 'ingred' in c.lower()][0]

print("Ingredient column:", ing_col)

# --- Ensure columns ---
for col in ['Health_Tags', 'TranslatedInstructions', 'Cuisine']:
    if col not in df_all.columns:
        df_all[col] = ''

# --- Helper functions ---
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def verify_user(username, password):
    if not os.path.exists(USERS_PATH):
        return False
    users = pd.read_csv(USERS_PATH)
    user = users[users['username'].str.lower() == username.lower()]
    return (not user.empty) and (user.iloc[0]['password'] == hash_password(password))

def normalize_tokens(text):
    """Return cleaned lowercase ingredient tokens."""
    if not isinstance(text, str) or text.strip() == "":
        return set()
    s = text.lower()
    s = re.sub(r'[\(\)\[\]\{\}\.;:/\\\"\'`]', ' ', s)
    stopwords = {
        'cup','cups','tbsp','tablespoon','tsp','gram','ml','slice','chopped',
        'finely','large','small','medium','taste','and','or','of','with',
        'for','in','the','a','an','plus','about','fresh','minced','ground',
        'optional','skinless','boneless','pieces','powder'
    }
    for w in stopwords:
        s = re.sub(r'\b' + re.escape(w) + r'\b', ' ', s)
    tokens = re.split(r'[, ]+', s.strip())
    return {t.strip().lower() for t in tokens if len(t) > 1}

# ------------------- ROUTES -------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    df_local = df_all.copy()
    if os.path.exists(USER_RECIPES_PATH):
        user_recipes = pd.read_csv(USER_RECIPES_PATH)
        df_local = pd.concat([df_local, user_recipes], ignore_index=True)

    predefined_tags = [
        "General", "Low_Carb", "Diabetic_Friendly", "High_Protein",
        "Gluten_Free", "Low_Fat", "Vegan", "Heart_Healthy"
    ]

    all_tags = set()
    for s in df_local['Health_Tags'].astype(str).fillna(''):
        for t in s.split(','):
            tag = t.strip().title()
            if tag:
                all_tags.add(tag)
    all_tags.update([t.title() for t in predefined_tags])
    health_options = sorted(list(all_tags))

    if request.method == 'POST':
        user_ingredients = request.form.get('ingredients', '').strip().lower()
        health_sel = request.form.get('health_condition', '').strip()
        session['last_search'] = user_ingredients
        session['last_health'] = health_sel
        return redirect(url_for('results'))

    return render_template("index.html", health_options=health_options, username=session.get("username"))


@app.route('/results')
def results():
    """Display 6 best recipes prioritized by least extra ingredients."""
    df_local = df_all.copy()
    if os.path.exists(USER_RECIPES_PATH):
        user_recipes = pd.read_csv(USER_RECIPES_PATH)
        df_local = pd.concat([df_local, user_recipes], ignore_index=True)

    user_ingredients = session.get('last_search', '')
    health_sel = session.get('last_health', '')

    if not user_ingredients:
        flash("Please enter ingredients first!", "warning")
        return redirect(url_for('index'))

    df = df_local.copy()
    if health_sel and health_sel.lower() != "general":
        df = df[df['Health_Tags'].str.lower().str.contains(health_sel.lower(), na=False)]
        if df.empty:
            flash(f"No recipes found for {health_sel}.", "warning")
            return redirect(url_for('index'))

    vec = TfidfVectorizer(max_features=600, stop_words='english')
    vec.fit(df[ing_col].fillna(''))
    user_tokens = normalize_tokens(user_ingredients)

    scored = []
    for _, row in df.iterrows():
        recipe_tokens = normalize_tokens(str(row.get(ing_col, '')))
        if not recipe_tokens:
            continue
        common = len(user_tokens & recipe_tokens)
        extras = len(recipe_tokens - user_tokens)
        missing = len(user_tokens - recipe_tokens)
        common_ratio = common / max(len(user_tokens), 1)

        for key in ['egg', 'chicken', 'mutton']:
            if key in user_tokens and key in recipe_tokens:
                common += 3  # boost for relevant protein items

        if common == 0:
            continue

        score = (5 * common) - (2 * extras) - (1 * missing) + (2 * common_ratio)
        row_data = row.to_dict()
        row_data.update({
            "match_score": score,
            "extra_ingredients": extras
        })
        scored.append(row_data)

    # Sort by least extras first, then by highest match score
    scored_sorted = sorted(scored, key=lambda x: (x["extra_ingredients"], -x["match_score"]))

    # Always show 6 results, random if many similar scores
    if len(scored_sorted) >= 6:
        results = random.sample(scored_sorted[:12], 6)  # top 12, random 6
    elif len(scored_sorted) > 0:
        results = scored_sorted[:6]
    else:
        results = df.sample(min(6, len(df))).to_dict(orient="records")

    return render_template("results.html",
                           recipes=results,
                           health_sel=health_sel,
                           username=session.get("username"))


# --- Add Recipe ---
@app.route('/add_recipe', methods=['GET', 'POST'])
def add_recipe():
    username = session.get('username', None)
    if not username:
        flash("Please login first to add a recipe!", "warning")
        return redirect(url_for('login'))

    if request.method == 'POST':
        recipe_name = request.form.get('name', '').strip()
        ingredients = request.form.get('ingredients', '').strip()
        instructions = request.form.get('instructions', '').strip()
        cuisine = request.form.get('cuisine', '').strip()
        health_tags = request.form.get('health_tags', '').strip()

        if not recipe_name or not ingredients:
            flash("Please fill in at least the recipe name and ingredients.", "danger")
            return redirect(url_for('add_recipe'))

        new_recipe = pd.DataFrame([{
            'TranslatedRecipeName': recipe_name,
            'Cleaned-Ingredients': ingredients,
            'TranslatedInstructions': instructions,
            'Cuisine': cuisine,
            'Health_Tags': health_tags if health_tags else 'General',
            'user': username
        }])

        if os.path.exists(USER_RECIPES_PATH):
            existing = pd.read_csv(USER_RECIPES_PATH)
            updated = pd.concat([existing, new_recipe], ignore_index=True)
        else:
            updated = new_recipe

        updated.to_csv(USER_RECIPES_PATH, index=False)
        flash("✅ Recipe added successfully!", "success")
        return redirect(url_for('index'))

    health_options = [
        "General", "Low_Carb", "Diabetic_Friendly", "High_Protein",
        "Gluten_Free", "Low_Fat", "Vegan", "Heart_Healthy"
    ]
    return render_template('add_recipe.html', username=username, health_options=health_options)


# --- Signup ---
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        users = pd.read_csv(USERS_PATH) if os.path.exists(USERS_PATH) else pd.DataFrame(columns=['username', 'password'])

        if username.lower() in [u.lower() for u in users['username'].values]:
            flash("Username already exists!", "danger")
            return redirect(url_for('signup'))

        new_user = pd.DataFrame([[username, hash_password(password)]], columns=['username', 'password'])
        users = pd.concat([users, new_user], ignore_index=True)
        users.to_csv(USERS_PATH, index=False)
        flash("Signup successful! Please login.", "success")
        return redirect(url_for('login'))
    return render_template('signup.html')


# --- Login ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if verify_user(username, password):
            session['username'] = username
            flash(f"Welcome, {username}!", "success")
            return redirect(url_for('index'))
        else:
            flash("Invalid credentials.", "danger")
    return render_template('login.html')


# --- Logout ---
@app.route('/logout')
def logout():
    session.pop('username', None)
    flash("You have logged out.", "info")
    return redirect(url_for('index'))


# --- Run ---
if __name__ == "__main__":
    print("\n✅ Flask server ready at: http://127.0.0.1:5000\n")
    app.run(debug=True, host="127.0.0.1", port=5000)
