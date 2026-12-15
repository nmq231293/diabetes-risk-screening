"use strict";

// Invented people for trying the page without filling in the form.
// Each story mentions only answers the model uses; tests/test_frontend_text.py checks that every one is accepted.
const SAMPLES = (() => {
  const no = Object.fromEntries([
    "heart_attack", "coronary_heart_disease", "stroke", "asthma", "copd", "depression", "kidney_disease", "arthritis",
    "difficulty_concentrating", "difficulty_walking", "difficulty_dressing", "difficulty_errands",
  ].map((field) => [field, "no"]));
  const base = {
    ...no, exercise_past_month: "yes", physical_unwell_days: 0, mental_unwell_days: 0, teeth_removed: "none",
    marital_status: "married", education: "college_graduate", home_ownership: "own", employment: "employed",
    smoking_status: "never", smokeless_tobacco: "not_at_all", e_cigarettes: "never", alcohol_frequency: "none",
    weight_unit: "kg", height_unit: "cm",
  };
  return [
    {
      name: "Woman, 25, young and active",
      story: "Exercises, has never smoked and feels in excellent health.",
      answers: {
        ...base, age: 25, sex: "female", weight: 58, height_cm: 165, general_health: "excellent", income: "75k_100k",
        alcohol_frequency: "per_month", alcohol_days: 3, drinks_per_occasion: 2, binge_occasions: 0,
      },
    },
    {
      name: "Woman, 38, with a little extra weight",
      story: "Works, gets no exercise and has about one bad week a month with stress. No known illness.",
      answers: {
        ...base, age: 38, sex: "female", weight: 76, height_cm: 163, general_health: "good", income: "50k_75k",
        exercise_past_month: "no", mental_unwell_days: 7,
      },
    },
    {
      name: "Woman, 68, healthy and retired",
      story: "Normal weight, exercises, has never smoked and has no long-term illness.",
      answers: {
        ...base, age: 68, sex: "female", weight: 62, height_cm: 162, general_health: "very_good", income: "50k_75k",
        employment: "retired",
      },
    },
    {
      name: "Man, 60, smokes every day",
      story: "Overweight, exercises, does not drink alcohol and says his health is good.",
      answers: {
        ...base, age: 60, sex: "male", weight: 90, height_cm: 175, general_health: "good", income: "50k_75k",
        education: "high_school_graduate", smoking_status: "current_every_day",
      },
    },
    {
      name: "Man, 52, living with obesity",
      story: "Used to smoke, has arthritis, gets no exercise and says his health is only fair.",
      answers: {
        ...base, age: 52, sex: "male", weight: 102, height_cm: 175, general_health: "fair", income: "35k_50k",
        physical_unwell_days: 5, exercise_past_month: "no", arthritis: "yes", smoking_status: "former",
      },
    },
    {
      name: "Man, 72, with several illnesses",
      story: "Has obesity, heart disease and kidney disease, finds walking hard and says his health is poor.",
      answers: {
        ...base, age: 72, sex: "male", weight_unit: "lb", weight: 230, height_unit: "ft_in", height_ft: 5, height_in: 8,
        general_health: "poor", physical_unwell_days: 15, exercise_past_month: "no", kidney_disease: "yes",
        heart_attack: "yes", coronary_heart_disease: "yes", difficulty_walking: "yes", employment: "retired",
        income: "15k_20k", smoking_status: "former", teeth_removed: "6_or_more",
      },
    },
  ];
})();
if (typeof module !== "undefined") module.exports = SAMPLES; // Node: tests
