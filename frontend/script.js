// Replace this with the FastAPI server URL
const API_URL = "http://127.0.0.1:8000/predict/";

// Add event listener to the form submission
document.getElementById("predictForm").addEventListener("submit", async(e) => {
    e.preventDefault(); // Prevent form from refreshing the page

    // Collect input values from the form
    const inputData = {
        age: parseInt(document.getElementById("age").value),
        sex: parseInt(document.getElementById("sex").value),
        cp: parseInt(document.getElementById("cp").value),
        trestbps: parseInt(document.getElementById("trestbps").value),
        chol: parseInt(document.getElementById("chol").value),
        fbs: parseInt(document.getElementById("fbs").value),
        restecg: parseInt(document.getElementById("restecg").value),
        thalach: parseInt(document.getElementById("thalach").value),
        exang: parseInt(document.getElementById("exang").value),
        oldpeak: parseFloat(document.getElementById("oldpeak").value),
        slope: parseInt(document.getElementById("slope").value),
        ca: parseInt(document.getElementById("ca").value),
        thal: parseInt(document.getElementById("thal").value)
    };

    try {
        // Send a POST request to the backend
        const response = await fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(inputData)
        });

        // Parse the JSON response
        const result = await response.json();
        console.log(result);

        // Display result on the frontend
        document.getElementById("result").innerText =
            `Prediction: ${result.Prediction}\n` +
            `Heart Disease Probability: ${result.Heart_Disease_Probability}%\n` +
            `No Heart Disease Probability: ${result.No_Heart_Disease_Probability}%`;
    } catch (error) {
        console.error("Error:", error);
        document.getElementById("result").innerText = "An error occurred during prediction.";
    }
});

// Add event listener to the submit button (alternative trigger)
document.getElementById("submitButton").addEventListener("click", () => {
    const inputData = {
        age: parseInt(document.getElementById("age").value),
        sex: parseInt(document.getElementById("sex").value),
        cp: parseInt(document.getElementById("cp").value),
        trestbps: parseInt(document.getElementById("trestbps").value),
        chol: parseInt(document.getElementById("chol").value),
        fbs: parseInt(document.getElementById("fbs").value),
        restecg: parseInt(document.getElementById("restecg").value),
        thalach: parseInt(document.getElementById("thalach").value),
        exang: parseInt(document.getElementById("exang").value),
        oldpeak: parseFloat(document.getElementById("oldpeak").value),
        slope: parseInt(document.getElementById("slope").value),
        ca: parseInt(document.getElementById("ca").value),
        thal: parseInt(document.getElementById("thal").value)
    };

    fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify(inputData),
        })
        .then((response) => response.json())
        .then((data) => {
            document.getElementById("result").innerText =
                data.Heart_Disease === 1 ?
                "The patient is at risk of heart disease." :
                "The patient is not at risk of heart disease.";
        })
        .catch((error) => console.error("Error:", error));
});