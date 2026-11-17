
# Weekly Hourly Projected AQI Using a Transformer Neural Network

A Transformer Neural Network (TNN) that forecasts the following week's hourly AQI using patterns of past data (AQI Components, Temperature, Humidity, PBLH, Wind Vectors, UV, and Fire Anomalies).



## How to Use:
Download all the files to your computer  

Open ( `Main.py` ) on your local computer  

Run the file in your chosen IDE or Terminal


## How It Works:
This project utilizes the core functions of WebScraping, Data Cleaning and Processing, and Model Building and Training.   

WebScraping and Data Cleaning and Processing was done inside the sub-folder of   
( `DataScrapingAndMerging` ).  

Contained in this folder are Python Files that was used to WebScrape data from   

**OpenMeteo** &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;and &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;**NASA FIRMS**  
&emsp;pm2.5 &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;total_fires                  
&emsp;pm10            &emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;total_fire_radiation_power        
&emsp;ozone                   
&emsp;nitrogen_dioxide           
&emsp;carbon_monoxide  
&emsp;sulphur_dioxide   
&emsp;uv_index  
&emsp;relative_humidity_2m  
&emsp;wind_speed_10m  
&emsp;wind_direction_10m  
&emsp;boundary_layer_height  
&emsp;temperature_2m  


These datas were then merged, cleaned, and preprocessed with a robust scaler. Once all data steps were completed, these datasets were split into 3 different parts: Training, Validation, and Testing. Where weights and biases saved from Training will be used for the validation and tuning which will shape the final forecasting model. 

## Libraries Used:
Pandas, sklearn, Numpy, Requests, Time, StringIO, DateTime, PyTorch, Math, and Matplotlib