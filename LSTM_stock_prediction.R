# Install required packages (run once)
install.packages("keras")
install.packages("quantmod")
install.packages("dplyr")
# Load required libraries
library(keras)
library(quantmod)
library(dplyr)
library(scales)
# Install Keras and TensorFlow backend
install_keras()  # This will install TensorFlow and Python automatically

# Download stock data for Apple from Yahoo Finance
getSymbols("AAPL", src = "yahoo", from = "2015-01-01", to = "2025-07-31")

# Use only the closing prices
stock_data <- Cl(AAPL)
# Plot the stock price history
plot(stock_data, main = "Apple Stock Prices", col = "blue")


#  Normalize the data
scaled_data <- scale(stock_data)
scaled_data <- as.numeric(scaled_data)

# Function to create sequences (sliding window) from the data
create_sequences <- function(data, n_steps) {
  x <- list()
  y <- list()
  for (i in 1:(length(data) - n_steps)) {
    x[[i]] <- data[i:(i + n_steps - 1)]
    y[[i]] <- data[i + n_steps]
  }
  list(
    x = array(unlist(x), dim = c(length(x), n_steps, 1)),
    y = array(unlist(y), dim = c(length(y), 1))
  )
}

n_steps <- 60
scaled_data <- as.numeric(scale(stock_data))

# Ensure enough data points
# Use floor() to avoid decimal when splitting 80%
split_index <- floor(0.8 * length(scaled_data))

# Split data into training and test sets
train_data <- scaled_data[1:split_index]
test_data <- scaled_data[(split_index - n_steps + 1):length(scaled_data)]

# Create sequences for training and testing
train <- create_sequences(train_data, n_steps)
test <- create_sequences(test_data, n_steps)

# Check the length of test$y
length(test$y)

library(keras)

model <- keras_model_sequential() %>%
  layer_lstm(units = 50, return_sequences = TRUE, input_shape = c(n_steps, 1)) %>%
  layer_lstm(units = 50, return_sequences = FALSE) %>%
  layer_dense(units = 25) %>%
  layer_dense(units = 1)

# Compile the model
model %>% compile(
  optimizer = 'adam',
  loss = 'mean_squared_error'
)

# Train the model
history <- model %>% fit(
  train$x, train$y,
  epochs = 20,
  batch_size = 32,
  validation_split = 0.1
)
# Make predictions on test data
predictions <- model %>% predict(test$x)

# Save scaling attributes for inverse transformation

scaled_data <- scale(stock_data)
scale_attr <- attr(scale(stock_data), "scaled:scale")
center_attr <- attr(scale(stock_data), "scaled:center")

# Inverse transform the actual and predicted values
actual <- test$y * scale_attr + center_attr
scaled_data <- as.numeric(scaled_data)
predictions <- model %>% predict(test$x)
unscaled_predictions <- predictions * scale_attr + center_attr


# Check the variables before plotting
summary(unscaled_predictions)
summary(actual)

length(actual)
length(unscaled_predictions)

head(actual)
head(unscaled_predictions)

any(is.na(actual))
any(is.na(unscaled_predictions))

any(!is.finite(actual))
any(!is.finite(unscaled_predictions))

# Filter only valid (finite) values for plotting

valid_idx <- which(is.finite(actual) & is.finite(unscaled_predictions))

plot(actual[valid_idx], type = 'l', col = "blue", main = "Actual vs Predicted", ylab = "Price")
lines(unscaled_predictions[valid_idx], col = "red")
legend("topleft", legend=c("Actual", "Predicted"), col=c("blue", "red"), lty=1)

# Optional: check again scale attributes
scaled_data <- scale(as.numeric(stock_data))
scale_attr <- attr(scaled_data, 'scaled:scale')
center_attr <- attr(scaled_data, 'scaled:center')
print(scale_attr)
print(center_attr)
plot(na.omit(actual), type = 'l', col = "blue", main = "Actual vs Predicted", ylab = "Price")

# Plot actual vs predicted
plot(actual, type = 'l', col = "blue", main = "Actual vs Predicted", ylab = "Price")
lines(unscaled_predictions, col = "red")
# Alternative plot using na.omit if needed
lines(na.omit(unscaled_predictions), col = "red")
