// -----------------------------------------
// Get HTML elements
// -----------------------------------------

const imageInput =
    document.getElementById("imageInput");

const preview =
    document.getElementById("preview");

const previewContainer =
    document.getElementById("previewContainer");

const analyzeButton =
    document.getElementById("analyzeButton");

const loading =
    document.getElementById("loading");

const result =
    document.getElementById("result");

const prediction =
    document.getElementById("prediction");

const confidence =
    document.getElementById("confidence");

const topPredictions =
    document.getElementById("topPredictions");

const probabilities =
    document.getElementById("probabilities");


// -----------------------------------------
// Image selection
// -----------------------------------------

imageInput.addEventListener(
    "change",
    function () {

        const file =
            imageInput.files[0];


        if (!file) {
            return;
        }


        // Create preview URL
        const imageURL =
            URL.createObjectURL(file);


        // Show image
        preview.src = imageURL;

        previewContainer.style.display =
            "block";


        // Hide previous result
        result.style.display =
            "none";

    }
);


// -----------------------------------------
// Analyze button
// -----------------------------------------

analyzeButton.addEventListener(
    "click",
    async function () {


        const file =
            imageInput.files[0];


        // Make sure image exists
        if (!file) {

            alert(
                "Please select a satellite image first."
            );

            return;
        }


        // ---------------------------------
        // Create form data
        // ---------------------------------

        const formData =
            new FormData();

        formData.append(
            "image",
            file
        );


        // ---------------------------------
        // Show loading
        // ---------------------------------

        loading.style.display =
            "block";

        result.style.display =
            "none";

        analyzeButton.disabled =
            true;


        try {


            // ---------------------------------
            // Send image to Flask API
            // ---------------------------------

            const response =
                await fetch(
                    "/predict",
                    {
                        method: "POST",
                        body: formData
                    }
                );


            // ---------------------------------
            // Convert response to JSON
            // ---------------------------------

            const data =
                await response.json();


            // ---------------------------------
            // Check for error
            // ---------------------------------

            if (!response.ok) {

                throw new Error(
                    data.error ||
                    "Prediction failed."
                );

            }


            // ---------------------------------
            // Display main prediction
            // ---------------------------------

            prediction.textContent =
                data.prediction;


            confidence.textContent =
                data.confidence + "%";


            // ---------------------------------
            // Clear old results
            // ---------------------------------

            topPredictions.innerHTML =
                "";

            probabilities.innerHTML =
                "";


            // ---------------------------------
            // Display Top 3
            // ---------------------------------

            data.top_predictions.forEach(
                function (item, index) {


                    const row =
                        document.createElement("div");

                    row.className =
                        "prediction-row";


                    row.innerHTML = `
                        <span class="rank">
                            ${index + 1}
                        </span>

                        <span class="class-name">
                            ${item.class}
                        </span>

                        <span class="percentage">
                            ${item.confidence}%
                        </span>
                    `;


                    topPredictions.appendChild(
                        row
                    );

                }
            );


            // ---------------------------------
            // Display all 10 probabilities
            // ---------------------------------

            data.probabilities.forEach(
                function (item) {


                    const row =
                        document.createElement("div");

                    row.className =
                        "probability-row";


                    row.innerHTML = `

                        <div class="probability-header">

                            <span>
                                ${item.class}
                            </span>

                            <span>
                                ${item.probability}%
                            </span>

                        </div>


                        <div class="progress-bar">

                            <div
                                class="progress"
                                style="width: ${item.probability}%"
                            >
                            </div>

                        </div>

                    `;


                    probabilities.appendChild(
                        row
                    );

                }
            );


            // ---------------------------------
            // Show results
            // ---------------------------------

            result.style.display =
                "block";


        }

        catch (error) {

            console.error(
                "Prediction error:",
                error
            );


            alert(
                "Something went wrong: " +
                error.message
            );

        }


        finally {

            loading.style.display =
                "none";

            analyzeButton.disabled =
                false;

        }

    }
);