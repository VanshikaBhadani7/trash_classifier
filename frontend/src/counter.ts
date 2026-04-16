// Simple utility that sets up a click counter for a button element.
export function setupCounter(element: HTMLButtonElement) {
  let counter = 0
  const setCounter = (count: number) => {
    counter = count
    element.innerHTML = `Count is ${counter}`
  }

  // Increment the counter every time the button is clicked.
  element.addEventListener('click', () => setCounter(counter + 1))
  setCounter(0)
}
