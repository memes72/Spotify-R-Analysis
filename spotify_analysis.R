######## Spotify Song Popularity - Data Mining Project
######## Justin Bailey

library(readr)
library(mgcv)
library(rpart)
library(rpart.plot)
library(boot)

######## Data

spotify_data <- read_csv("spotify_top200.csv")

str(spotify_data)

######## Sampling (dataset has over 65000 rows and my computer was struggling to load it)

set.seed(1)
spotify_sample = spotify_data[sample(nrow(spotify_data), 5000), ]

######## Categorical variables that needed to be treated as such

spotify_sample$'# of Artist' <- as.factor(spotify_sample$'# of Artist')
spotify_sample$'# of Nationality' <- as.factor(spotify_sample$'# of Nationality')
spotify_sample$Nationality <- as.factor(spotify_sample$Nationality)
spotify_sample$Continent <- as.factor(spotify_sample$Continent)

######## Exploratory Data Analysis

pie(table(spotify_sample$'# of Artist'), main = "# of Artist")
pie(table(spotify_sample$'# of Nationality'), main = "# of Nationality")

table(spotify_sample$Nationality)
table(spotify_sample$Continent)

boxplot(spotify_sample$Rank, main = "Rank")
boxplot(spotify_sample$Danceability, main = "Danceability")
boxplot(spotify_sample$Energy, main = "Energy")
boxplot(spotify_sample$Loudness, main = "Loudness")
boxplot(spotify_sample$Speechiness, main = "Speechiness")
boxplot(spotify_sample$Acousticness, main = "Acousticness")
boxplot(spotify_sample$Instrumentalness, main = "Instrumentalness")
boxplot(spotify_sample$Valence, main = "Valence")

######## Sticking to Spotify's core metrics (dropped Date, artist names, nationality, points)

spotify_sample <- spotify_sample[, c("Rank", "Danceability", "Energy", "Loudness",
                                     "Speechiness", "Acousticness", "Instrumentalness",
                                     "Valence")]

######## Train / test split

index <- sample(nrow(spotify_sample), 4500)
spotify_train <- spotify_sample[index, ]
spotify_test <- spotify_sample[-index, ]

######## (ii) Linear Regression

lm_1 <- lm(Rank ~ ., data = spotify_train)

summary(lm_1)

######## Variable Selection

nullmodel = lm(Rank ~ 1, data = spotify_train)
fullmodel = lm(Rank ~ ., data = spotify_train)
lm_optimal <- step(fullmodel, direction = "backward")

summary(lm_optimal)

######## Model Comparison (in-sample)

AIC(lm_1)
BIC(lm_1)
AIC(lm_optimal)
BIC(lm_optimal)

######## Residual diagnosis

plot(lm_optimal)

######## Out-of-Sample Comparison

pi1 <- predict(lm_1, spotify_test)
mean(pi1 - spotify_test$Rank)^2 # getting MSE
pi2 <- predict(lm_optimal, spotify_test)
mean(pi2 - spotify_test$Rank)^2 # getting MSE

######## cross validation, 10 fold

library(boot)
cv_lm1 <- glm(Rank ~ ., data = spotify_sample)
cv.glm(data = spotify_sample, glmfit = cv_lm1, K = 10)$delta[2]
cv_optimal <- glm(Rank ~ Danceability + Energy + Loudness + Acousticness + Valence, data = spotify_sample)
cv.glm(data = spotify_sample, glmfit = cv_optimal, K = 10)$delta[2]

######## (iii) Generalized Additive Model

gam_test <- gam(Rank ~ s(Danceability, k = 12) +
                  s(Energy, k = 12) +
                  s(Loudness, k = 12) +
                  s(Speechiness, k = 12) +
                  s(Acousticness, k = 12) +
                  s(Instrumentalness, k = 12) +
                  s(Valence, k = 12), data = spotify_train, method = 'REML')

summary(gam_test)

######## Improving the GAM model

gam.check(gam_test) ########## indicates that our k value is too low, so trying again with k = 50 to see

######## Interpreting GAM

plot(gam_test, select = 1, shade = TRUE)  #danceability
plot(gam_test, select = 2, shade = TRUE)  #energy
plot(gam_test, select = 3, shade = TRUE)  #loudness
plot(gam_test, select = 4, shade = TRUE)  #speechiness
plot(gam_test, select = 5, shade = TRUE)  #acousticness
plot(gam_test, select = 6, shade = TRUE)  #instrumentalness
plot(gam_test, select = 7, shade = TRUE)  #valence

gam_optimal <- gam(Rank ~ s(Danceability, k = 50) +
                     s(Energy, k = 50) +
                     s(Loudness, k = 50) +
                     s(Speechiness, k = 50) +
                     s(Acousticness, k = 50) +
                     s(Instrumentalness, k = 50) +
                     s(Valence, k = 50), data = spotify_train, method = 'REML')

summary(gam_optimal) ##### very slightly better adj r squared,

gam.check(gam_optimal) #### gam check function indicates that k

plot(gam_optimal, select = 1, shade = TRUE)  #danceability
plot(gam_optimal, select = 2, shade = TRUE)  #energy
plot(gam_optimal, select = 3, shade = TRUE)  #loudness
plot(gam_optimal, select = 4, shade = TRUE)  #speechiness
plot(gam_optimal, select = 5, shade = TRUE)  #acousticness
plot(gam_optimal, select = 6, shade = TRUE)  #instrumentalness
plot(gam_optimal, select = 7, shade = TRUE)  #valence

######## Model comparison, LR vs GAM

AIC(lm_optimal)
AIC(gam_optimal)

######## Extra Model (Decision Tree)

tree_1 <- rpart(Rank ~ ., data = spotify_train)
rpart.plot(tree_1)

printcp(tree_1)
optimal_tree <- prune(tree_1, cp = tree_1$cptable[which.min(tree_1$cptable[, "xerror"]), "CP"])
rpart.plot(optimal_tree)

######## Final out-of-sample comparison

pi_lm <- predict(lm_optimal, spotify_test)
mean(pi_lm - spotify_test$Rank)^2 # getting MSE
pi_gam <- predict(gam_optimal, spotify_test)
mean(pi_gam - spotify_test$Rank)^2 # getting MSE
pi_tree <- predict(optimal_tree, spotify_test)
mean(pi_tree - spotify_test$Rank)^2
