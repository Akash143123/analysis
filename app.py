import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

#files
file1 = pd.read_csv("data/fear_greed_index.csv")
file2 = pd.read_csv("data/historical_data.csv")

# eda
file1.columns = file1.columns.str.lower().str.strip()
file2.columns = file2.columns.str.lower().str.strip()

# taking useful columns
d1 = [x for x in file1.columns if "date" in x or "time" in x][0]
c1 = [x for x in file1.columns if "class" in x][0]

t1 = [x for x in file2.columns if "time" in x][0]
p1 = [x for x in file2.columns if "pnl" in x][0]


file1[d1] = pd.to_datetime(file1[d1]).dt.date
file2[t1] = pd.to_datetime(file2[t1]).dt.date

#combining
mix = pd.merge(file2, file1, left_on=t1, right_on=d1, how="inner")

#remove unwamted values
mix = mix.dropna(subset=[p1, c1])

# graphs
g1 = mix.groupby(c1)[p1].mean()

plt.figure()
g1.plot(kind='bar')
plt.title("pnl vs mood")
plt.savefig("graph1.png")
plt.show()

#graph2
mix["check"] = (mix[p1] > 0).astype(int)
g2 = mix.groupby(c1)["check"].mean()

plt.figure()
g2.plot(kind='bar')
plt.title("win rate")
plt.savefig("graph2.png")
plt.show()

#corelation
mix["num"] = mix[c1].astype('category').cat.codes

corrThing = mix[[p1, "num"]].corr()
print(corrThing)

corrThing.to_csv("corr.csv")

#ml
Xstuff = mix[["num"]]
ystuff = mix[p1]

xtr, xte, ytr, yte = train_test_split(Xstuff, ystuff, test_size=0.2)

m = LinearRegression()
m.fit(xtr, ytr)

guess = m.predict(xte)

# checking
err = mean_squared_error(yte, guess)
score = r2_score(yte, guess)

print("error:", err)
print("score:", score)

# saving
out = pd.DataFrame({
    "real": yte,
    "guess": guess
})

out.to_csv("out.csv", index=False)

with open("model.txt", "w") as f:
    f.write("err=" + str(err) + "\n")
    f.write("score=" + str(score))